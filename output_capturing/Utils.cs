using SharpUtility.Extension;
using SharpUtility.Helper;
using System.Reflection;
using TransformersSharp.Extension;
using TransformersSharp.Helper;
using TransformersSharp.Model;
using TransformersSharp.modeling_outputs;
using TransformersSharp.modeling_utils;
using static TorchSharp.torch;

namespace TransformersSharp.output_capturing
{
    public class Utils
    {
        internal static Dictionary<string, dynamic> _CAN_RECORD_REGISTRY = new Dictionary<string, dynamic>();
        private static CompileableContextVar<Dictionary<string, List<OutputRecorder>>> _active_collector = null;

        static Utils()
        {
            _active_collector = new CompileableContextVar<Dictionary<string, List<OutputRecorder>>>("output_collector");
        }

        /// <summary>
        /// Decorator to intercept specific layer outputs through hooks. The hooks are installed only once and lazily,
        /// the first time output capture is requested with the `output_xxx` kwargs/config.
        /// The implementation is fully context/thread safe, except when using `torch.compile`, as dynamo is unable to trace
        /// through `ContextVar` methods.
        /// </summary>
        /// <param name="func"></param>
        /// <param name="tie_last_hidden_states"></param>
        /// <returns></returns>
        public static ModelOutput capture_outputs(MethodInfo methodInfo, PreTrainedModel model, ModelForwardInfo info, bool tie_last_hidden_states = true)
        {
            var kwargs = info.kwargs;

            // Pop it so that internal modules always return a dict even if False is requested
            var return_dict = kwargs.pop("return_dict", model.config.getattr("return_dict", true));

            // _can_record_outputs is None by default
            var capturable_flags = _CAN_RECORD_REGISTRY.get<Dictionary<string, dynamic>>(model.GetType().FullName) ?? new Dictionary<string, dynamic>();

            Dictionary<string, dynamic> recordable_keys = capturable_flags.Keys.ToDictionary(k => $"output_{k}", k => kwargs.get($"output_{k}", model.config.getattr<bool?>($"output_{k}", false))??false as dynamic);

            // For BC as cross-attentions used to be captured with `output_attentions`
            if (capturable_flags.ContainsKey("cross_attentions"))
            {
                recordable_keys["output_cross_attentions"] = kwargs.get("output_attentions", model.config.getattr("output_attentions", false));
            }

            // The sam model variants need this annoying exception as well...
            if (capturable_flags.ContainsKey("mask_decoder_attentions"))
            {
                recordable_keys["output_mask_decoder_attentions"] = kwargs.get("output_attentions", model.config.getattr("output_attentions", false));
            }

            var collected_outputs = recordable_keys.Where(item => item.Value).ToDictionary(item => item.Key.Replace("output_", ""), item => new List<OutputRecorder>());

            // We accept a list of layer indices as `output_hidden_states`, to capture only specific layer outputs - in this case
            // we need to add the layers to the `collected_outputs`'s dict to tell the hook which ones we need
            if (recordable_keys.ContainsKey("output_hidden_states") &&
            (ObjectHelper.IsListOrTuple(recordable_keys["output_hidden_states"]) || recordable_keys["output_hidden_states"] is HashSet<bool>))
            {
                collected_outputs["_hidden_states_layers"] = recordable_keys["output_hidden_states"].ToHashSet();
            }

            // Make sure hooks are installed if we need to collect outputs
            if (collected_outputs.Count > 0)
            {
                maybe_install_capturing_hooks(model);
            }

            // Let's activate the output collector hooks if needed!
            var output_token = _active_collector.set(collected_outputs);

            // Run the forward
            dynamic outputs = null;

            try
            {
                outputs = MethodHelper.Invoke(methodInfo, model, new Dictionary<string, dynamic>() { { "input", info} }) as BaseModelOutput;
            }
            // Reset the states
            finally
            {
                _active_collector.reset(output_token);
            }

            var hidden_states_layers = collected_outputs.pop("_hidden_states_layers", null);

            // Inject collected outputs into model output (return everything as tuples for BC)
            foreach (var key in collected_outputs.Keys)
            {
                if (key == "hidden_states")
                {
                    // If we specifically don't tie, or did not capture the last layer, do nothing
                    if (!tie_last_hidden_states || (hidden_states_layers is not null && collected_outputs[key][-1] is null))
                    {

                    }
                    else if ((outputs as object).hasattr("vision_hidden_states"))
                    {
                        collected_outputs[key] = collected_outputs[key][..^1];
                        collected_outputs[key].Add(outputs.vision_hidden_states);
                    }
                    else if ((outputs as object).hasattr("last_hidden_state"))
                    {
                        collected_outputs[key] = collected_outputs[key][..^1];
                        collected_outputs[key].Add(outputs.last_hidden_state);
                    }
                }

                outputs[key] = collected_outputs[key];
            }

            if (return_dict == false)
            {
                outputs = outputs.to_tuple();
            }

            return outputs;
        }

        /// <summary>
        /// Check if the model already has output capturing hooks installed, and install them if it is not already the
        /// case.
        /// Note that this is thread - safe, in case 2 (or more) threads want to install them concurrently.
        /// </summary>
        /// <param name="model"></param>
        public static void maybe_install_capturing_hooks(PreTrainedModel model)
        {
            // First check
            if (model.getattr("_output_capturing_hooks_installed", false))
            {
                return;
            }

            // Second check, in case several threads entered this function concurrently and did not return on the
            // previous check
            if (model.getattr("_output_capturing_hooks_installed", false))
            {
                return;
            }

            // This will install the hooks and mark the model as hooked
            install_all_output_capturing_hooks(model);
        }

        /// <summary>
        /// Install the output recording hooks on all the modules in `model`. This will take care of correctly dispatching
        /// the `_can_record_outputs` property of each individual submodels in case of composite models.
        /// </summary>
        /// <param name="model"></param>
        /// <param name="prefix"></param>
        public static void install_all_output_capturing_hooks(nn.Module<ModelForwardInfo, ModelOutput> model, string prefix = null)
        {
            // _can_record_outputs is None by default
            var capture_flags = _CAN_RECORD_REGISTRY.get<Dictionary<string, dynamic>>(model.GetType().FullName) ?? new Dictionary<string, dynamic>(); // there is a weak ref for executorch

            var capture_tasks = new List<(string, OutputRecorder)>();

            foreach (var item in capture_flags)
            {
                var key = item.Key;
                dynamic layer_specs = item.Value;

                if (!ObjectHelper.IsList(layer_specs))
                {
                    layer_specs = new List<dynamic>() { layer_specs };
                }

                for (var i = 0; i < layer_specs.Count; i++)
                {
                    var specs = layer_specs[i];

                    if (!(specs is OutputRecorder))
                    {
                        var index = key.Contains("hidden_states") ? 0 : 1;
                        var class_name = !(specs is string) ? null : specs;
                        var target_class = !(specs is string) ? specs : null;
                        specs = new OutputRecorder() { target_class = target_class, index = index, class_name = class_name };
                    }

                    capture_tasks.Add((key, specs));
                }
            }

            // Install the hooks
            prefix = prefix ?? "";
            recursively_install_hooks(model, prefix, capture_tasks);

            // Mark the model as already hooked
            model.setattr("_output_capturing_hooks_installed", true);
        }

        /// <summary>
        /// Recursively install all output capturing hooks on all submodules of `parent_module`.
        /// Note that we need to use this recursive approach instead of simply iterating over all modules, because we want
        /// to respect the `capture_tasks` of all individual submodels(`PreTrainedModel` instances) in the graph.That is, once
        /// we reach a submodel in the graph, its children should use this submodel's `capture_tasks`, but other parts of the graph
        /// should not.
        /// </summary>
        /// <param name="parent_module"></param>
        /// <param name="module_name"></param>
        /// <param name="capture_tasks"></param>
        public static void recursively_install_hooks(nn.Module<ModelForwardInfo, ModelOutput> parent_module, string module_name, List<(string, OutputRecorder)> capture_tasks)
        {
            foreach (var (name, module) in parent_module.named_children())
            {
                // Keep dispatching the same `capture_tasks`
                if (!(module is PreTrainedModel))
                {
                    recursively_install_hooks(module as nn.Module<ModelForwardInfo, ModelOutput>, $"{module_name}.{name}", capture_tasks);
                }
                // New Submodel: we need to dispatch its own `capture_tasks`
                else
                {
                    install_all_output_capturing_hooks(module as nn.Module<ModelForwardInfo, ModelOutput>, prefix: $"{module_name}.{name}");
                }
            }

            // Potentially install the hook on current `parent_module`
            foreach (var (key, specs) in capture_tasks)
            {
                // Check if the spec matches the target class
                var match_target_class = specs.target_class is not null && parent_module.GetType() == specs.target_class;

                // This check is for multimodals where only backbone layer suffix is available
                var match_class_name = specs.class_name is not null && module_name.EndsWith(specs.class_name);

                if (match_target_class || match_class_name)
                {
                    // If the spec has a specified layer name, check it
                    if (specs.layer_name is not null)
                    {
                        // Format the target layer name to have one dot on both sides
                        var target_layer_name = specs.layer_name.Trim('.');
                        target_layer_name = "." + target_layer_name + ".";

                        // Match it against the module name (with a trailing dot to match in case the target is trailing)
                        var matches = (module_name + ".").Contains(target_layer_name);

                        if (!matches)
                        {
                            continue;
                        }
                    }

                    install_output_capuring_hook(parent_module, key, specs.index, specs.capture_initial_hidden_state);
                }
            }
        }

        /// <summary>
        /// Install the forward hook needed to capture the output described by `key` and `index` in `module`.
        /// </summary>
        /// <param name="module"></param>
        /// <param name="key"></param>
        /// <param name="index"></param>
        /// <param name="capture_initial_hidden_state"></param>
        public static void install_output_capuring_hook(nn.Module<ModelForwardInfo,ModelOutput> module, string key, int index, bool capture_initial_hidden_state = true)
        {
            Func<nn.Module<ModelForwardInfo, ModelOutput>, ModelForwardInfo, ModelOutput, ModelOutput> output_capturing_hook = (module, info, output) =>
            {
                // Get the current thread-local collector
                Dictionary<string, dynamic> collected_outputs = _active_collector.get().ToDictionary(item=>item.Key, item=> item.Value as dynamic); ////to do

                // If it's None or not a key we want to capture, simply return, the hook is inactive
                if (collected_outputs is null || !collected_outputs.ContainsKey(key))
                {
                    return null;
                }

                // Optionally capture only some layer's hidden_states
                var hidden_states_layers = collected_outputs.GetValueOrDefault("_hidden_states_layers")??new List<dynamic>();

                // Historically, the first hidden_states output is actually the input of layer 0 (or inputs_embeds), so the hidden_states outputs
                // have length `num_hidden_layers + 1`. When we request a list of explicit layers to capture, do not add this into the result, so
                // that the indexing of the output is the same as the actual requested layers
                if (capture_initial_hidden_state
                    && key == "hidden_states"
                    && LengthHelper.GetLength(collected_outputs[key]) == 0
                    && hidden_states_layers is null)
                {
                    collected_outputs[key].Add(info.input_features); ////to do
                }

                // If we are capturing only some layer's hidden_states, skip capture if not part of the requested indices
                if(key == "hidden_states" && hidden_states_layers is not null)
                {
                    var current_layer_idx = LengthHelper.GetLength(collected_outputs[key]);

                    //if(!hidden_states_layers.Contains(current_layer_idx)) ////to do
                    //{
                    //    collected_outputs[key].Add(null);
                    //    return;
                    //}

                    var baseOutput = output as BaseModelOutput;

                    dynamic result = index == 0 ? baseOutput.last_hidden_state : (index == 1 ? baseOutput.attentions : baseOutput.hidden_states); ////to do

                    if(!ObjectHelper.IsListOrTuple(output))
                    {
                        collected_outputs[key].Add(output);
                    }
                    else if(result is not null)
                    {
                        collected_outputs[key].Add(result); ////to do
                    }
                }

                return null;
            };

            module.register_forward_hook(output_capturing_hook);             
        }
    }
}
