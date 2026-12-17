using Newtonsoft.Json;
using NumSharp;
using SharpUtility.Extension;
using SharpUtility.Helper;
using System.Reflection;
using TorchSharp;
using TorchSharpUtility.Helper;
using TransformersSharp.cache_utils;
using TransformersSharp.configuration_utils;
using TransformersSharp.distributed;
using TransformersSharp.Extension;
using TransformersSharp.feature_extraction_utils;
using TransformersSharp.generation.configuration_utils;
using TransformersSharp.generation.continuous_batching;
using TransformersSharp.generation.logits_process;
using TransformersSharp.generation.stopping_criteria;
using TransformersSharp.generation.streamers;
using TransformersSharp.integrations;
using TransformersSharp.Model;
using TransformersSharp.modeling_outputs;
using TransformersSharp.modeling_utils;
using TransformersSharp.tokenization;
using TransformersSharp.tokenization_utils;
using TransformersSharp.typing;
using TransformersSharp.utils;
using static TorchSharp.torch;
using NotImplementedError = PyException.common.NotImplementedError;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.generation.utils
{
    /// <summary>
    /// A class containing all functions for auto-regressive text generation, to be used as a mixin in model classes.
    /// Inheriting from this class causes the model to have special generation-related behavior, such as loading a
    /// `GenerationConfig` at initialization time or ensuring `generate`-related tests are run in `transformers` CI.
    /// </summary>
    public class GenerationMixin : ContinuousMixin
    {
        public virtual PreTrainedModel model { get; set; }
        // Should be overwritten by models that can generate non-text output
        public string[] output_modalities = ["text"];

        public async Task adjust_generation_fn(GenerativePreTrainedModel gmodel, GenerationConfig generation_config, bool from_auto_class,
            bool from_pipeline, string pretrained_model_name_or_path, string cache_dir, bool force_download, dynamic proxies, bool local_files_only,
            dynamic token, string revision, string subfolder, bool trust_remote_code, Dictionary<string, dynamic> kwargs = null)
        {
            if (model.can_generate() && generation_config is not null)
            {
                this.generation_config = GenerationConfig.from_dict(JsonConvert.DeserializeObject<Dictionary<string, dynamic>>(JsonConvert.SerializeObject(generation_config))).Item1;
            }
            else if (model.can_generate() && pretrained_model_name_or_path is not null)
            {
                var repo_loading_kwargs = new Dictionary<string, dynamic>()
                {
                    {"cache_dir", cache_dir},
                    {"force_download", force_download},
                    {"proxies", proxies},
                    {"local_files_only", local_files_only},
                    {"token", token},
                    {"revision", revision },
                    {"subfolder", subfolder },
                    {"_from_auto", from_auto_class},
                    {"_from_pipeline", from_pipeline }
                };

                repo_loading_kwargs.update(kwargs);

                // Load generation config
                try
                {
                    this.generation_config = (await GenerationConfig.from_pretrained(
                       pretrained_model_name_or_path,
                       kwargs: repo_loading_kwargs)).Item1;
                }
                catch (Exception ex)
                {
                    LogHelper.LogInfo("Generation config file not found, using a generation config created from the model config.");

                    repo_loading_kwargs["_from_auto"] = from_auto_class;
                    repo_loading_kwargs["_from_pipeline"] = from_pipeline;
                    repo_loading_kwargs["_from_model_config"] = true;

                    this.generation_config = (await GenerationConfig.from_pretrained(pretrained_model_name_or_path,
                    config_file_name: "config.json",
                    kwargs: repo_loading_kwargs)).Item1;
                }

                // Load custom generate function if `pretrained_model_name_or_path` defines it (and override `generate`)
                if (this.hasattr("load_custom_generate") && trust_remote_code)
                {
                    try
                    {
                        var custom_generate = this.load_custom_generate(pretrained_model_name_or_path, trust_remote_code: trust_remote_code, repo_loading_kwargs);

                        ////to do
                    }
                    catch (Exception ex)
                    {
                    }
                }
            }
        }

        /// <summary>
        /// Loads and returns a custom generate function, given a model repo.
        /// </summary>
        /// <param name="pretrained_model_name_or_path"></param>
        /// <param name="trust_remote_code"></param>
        /// <param name="args"></param>
        /// <returns></returns>
        public dynamic load_custom_generate(string pretrained_model_name_or_path = null, bool? trust_remote_code = null, Dictionary<string, dynamic> args = null)
        {
            return null; ////to do
        }

        /// <summary>
        /// Prepare the model inputs for generation. Notable steps include selecting the correct input key and cloning when appropriate,
        /// creating position_ids from the attention_mask when missing, slicing inputs and converting 2D attention masks to 4D for
        /// compilable caches, and finally forwarding all additional keyword arguments unchanged to the model's forward pass.
        /// 
        /// See the forward pass in the model documentation for expected arguments(different models might have different
        /// requirements for e.g. `past_key_values`). This function should work as is for most LLMs.
        /// </summary>
        /// <param name="input_ids"></param>
        /// <param name="next_sequence_length"></param>
        /// <param name="past_key_values"></param>
        /// <param name="attention_mask"></param>
        /// <param name="inputs_embeds"></param>
        /// <param name="is_first_iteration"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public virtual Dictionary<string, dynamic> prepare_inputs_for_generation(GenerativePreTrainedModel gmodel, torch.Tensor input_ids, long? next_sequence_length = null, Cache past_key_values = null,
            torch.Tensor attention_mask = null, torch.Tensor inputs_embeds = null, bool? is_first_iteration = false, ModelOutput kwargs = null)
        {
            kwargs ??= new ModelOutput();

            past_key_values ??= kwargs.get<Cache>("past_key_values", null);

            // Instantiate output
            var model_inputs = new Dictionary<string, dynamic>();

            // 1. Prepare base model inputs
            var input_ids_key = gmodel.config.is_encoder_decoder ? "decoder_input_ids" : "input_ids";

            long batch_size = 1;
            long sequence_length = 1;

            // if `inputs_embeds` are passed, we only want to use them in the 1st generation step for every prompt.
            if (!gmodel.config.is_encoder_decoder && inputs_embeds is not null && is_first_iteration == true)
            {
                model_inputs[input_ids_key] = null;
                var prompt_embeds = next_sequence_length is not null
                                   ? inputs_embeds[TensorIndex.Colon, ^(int)next_sequence_length.Value.., TensorIndex.Colon]
                                   : inputs_embeds;
                model_inputs["inputs_embeds"] = prompt_embeds.clone();
                (batch_size, sequence_length) = (prompt_embeds.shape[0], prompt_embeds.shape[1]);
            }
            else
            {
                // `clone` calls in this function ensure a consistent stride. See #32227
                input_ids = next_sequence_length is not null ? input_ids[TensorIndex.Colon, ^(int)next_sequence_length.Value..] : input_ids;
                model_inputs[input_ids_key] = input_ids.clone();
                (batch_size, sequence_length) = (input_ids.shape[0], input_ids.shape[1]);  // we slice here as some models may have them 3D
            }

            // 2. Add important inputs
            if (past_key_values is not null)
            {
                model_inputs["past_key_values"] = past_key_values;
            }

            var position_ids_key = gmodel.config.is_encoder_decoder ? "decoder_position_ids" : "position_ids";
            var position_ids = kwargs.pop<torch.Tensor>(position_ids_key, null);
            var token_type_ids = kwargs.pop<torch.Tensor>("token_type_ids", null);

            if (position_ids is not null)
            {
                model_inputs[position_ids_key] = position_ids;
            }

            if (token_type_ids is not null)
            {
                model_inputs["token_type_ids"] = token_type_ids;
            }

            // 3. Slice model inputs if it's an input that should have the same length as `input_ids`
            foreach (var model_input_name in ArrayHelper.GetArray(position_ids_key, "token_type_ids", "mm_token_type_ids"))
            {
                var model_input = model_inputs.get<torch.Tensor>(model_input_name);

                if (model_input is not null && model_input.shape.LastOrDefault() != sequence_length)
                {
                    // Input can be 2D or 3D, and we always slice on `seq-length` (last dim)
                    model_input = model_input[TensorIndex.Ellipsis, ^(int)sequence_length..].clone();
                    model_inputs[model_input_name] = model_input;
                }
            }

            // 4. Create 4D attention mask is we are using a compilable cache (important for performant compiled forward pass)
            var encoder_attention_mask = gmodel.config.is_encoder_decoder ? attention_mask : null;
            var attention_mask_key = gmodel.config.is_encoder_decoder ? "decoder_attention_mask" : "attention_mask";
            attention_mask = gmodel.config.is_encoder_decoder ? kwargs.pop<torch.Tensor>("decoder_attention_mask", null) : attention_mask;

            if (past_key_values?.is_compileable == true && attention_mask is not null && attention_mask.ndim == 2)
            {
                var args = new Dictionary<string, dynamic>()
                {
                    // The following kwargs are not used in the main function - only on a few models with overloaded `create_masks_for_generate`
                    { "token_type_ids", model_inputs.get<dynamic>("token_type_ids")},
                    { "mm_token_type_ids", model_inputs.get<dynamic>("mm_token_type_ids") },
                    { "is_first_iteration" , is_first_iteration}
                };

                // Some models may overwrite the general one
                attention_mask = TransformersSharp.utils.masking_utils.create_masks_for_generate(
                                config: gmodel.config,
                                // we only need batch size, seq_length, dtype and device here - so we pass a 0-sized tensor with only the metadata
                                inputs_embeds: torch.empty([batch_size, sequence_length, 0], dtype: gmodel.dtype, device: input_ids.device),
                                attention_mask: attention_mask,
                                past_key_values: model_inputs.get<Cache>("past_key_values"),
                                position_ids: model_inputs.get<torch.Tensor>(position_ids_key),
                                block_sequence_ids: model_inputs.get<torch.Tensor>("block_sequence_ids"),
                                kwargs: args);
            }

            if (attention_mask is not null)
            {
                model_inputs[attention_mask_key] = attention_mask;
            }

            if (encoder_attention_mask is not null)
            {
                model_inputs["attention_mask"] = encoder_attention_mask;
            }

            // 5. Forward ALL kwargs that are uninitialized, e.g. `use_cache` (except a few exceptions)
            string[] kwargs_to_avoid_forwarding = ["labels", "next_sequence_length"];

            foreach (var (key, value) in kwargs)
            {
                // Those keys are never forwarded
                if (kwargs_to_avoid_forwarding.Contains(key))
                {
                    continue;
                }
                // Those keys are forwarded only during prefill (or the first forward of a new batch of inputs, such as with cache
                // continuation), or without a cache
                else if (generation.utils.generation_utils.MULTIMODAL_INPUTS_TO_DROP_OUTSIDE_PREFILL.Contains(key)
                    && is_first_iteration != true && kwargs.get<bool>("use_cache", true))
                {
                    continue;
                }
                else if (!model_inputs.ContainsKey(key))
                {
                    model_inputs[key] = value;
                }
            }

            var forwardParameterNames = MethodHelper.GetMethodParameterNames(this.GetType(), "forward");

            // BC for remote code models only: create `cache_position` on the fly here, as we don't want to maintain them in kwargs
            // between `forward`s
            if (gmodel.is_remote_code() && forwardParameterNames is not null && forwardParameterNames.Contains("cache_position"))
            {
                LogHelper.LogWarnning("The remote code model you are currently using seems to expect `cache_position`. This arg has been " +
                                      "removed from the Transformers library, and will stop being created in `generate` even for remote code models " +
                                      "in a future release. Please open a PR on the remote code hub repo to remove any usage of `cache_position`.");

                var past_seen_tokens = past_key_values is not null ? past_key_values.get_seq_length() : 0;
                var cache_position = torch.arange(sequence_length, device: input_ids.device) + past_seen_tokens;

                model_inputs["cache_position"] = cache_position;
            }

            // 6. Move the tensors the forward consumes onto the model device, right before the call.
            // It lets the caller intentionally keep inputs on a different device (e.g. Neuron/TPU) so
            // the generation loop's growing-tensor bookkeeping stays off-device.
            var input_tensor = model_inputs.get<torch.Tensor>("inputs_embeds", model_inputs[input_ids_key] as torch.Tensor);  // input_ids is None for embeds

            if (gmodel.device.type != DeviceType.META && input_tensor is not null && input_tensor.device != gmodel.device)
            {
                foreach (var (key, value) in model_inputs)
                {
                    if (value is torch.Tensor tensor)
                    {
                        model_inputs[key] = tensor.to(gmodel.device);
                    }
                }
            }

            return model_inputs;
        }

        /// <summary>
        /// Generates sequences of token ids for models with a language modeling head.
        /// </summary>
        /// <param name="this"></param>
        /// <param name="input_features"></param>
        /// <param name="generation_config"></param>
        /// <param name="logits_processor"></param>
        /// <param name="stopping_criteria"></param>
        /// <param name="prefix_allowed_tokens_fn"></param>
        /// <param name="synced_gpus"></param>
        /// <param name="assistant_model"></param>
        /// <param name="streamer"></param>
        /// <param name="negative_prompt_ids"></param>
        /// <param name="negative_prompt_attention_mask"></param>
        /// <param name="custom_generate"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public virtual dynamic generate(GenerativePreTrainedModel gmodel,
                                        torch.Tensor input_features = null,
                                        GenerationConfig generation_config = null,
                                        LogitsProcessorList logits_processor = null,
                                        StoppingCriteriaList stopping_criteria = null,
                                        Func<int, torch.Tensor, List<int>> prefix_allowed_tokens_fn = null,
                                        bool? synced_gpus = null,
                                        PreTrainedModel assistant_model = null,
                                        BaseStreamer streamer = null,
                                        torch.Tensor negative_prompt_ids = null,
                                        torch.Tensor negative_prompt_attention_mask = null,
                                        dynamic custom_generate = null,
                                        Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            MethodInfo decoding_method = null;

            // 0.a. If requested, load an arbitrary generation recipe from the Hub and run it instead
            var trust_remote_code = kwargs.pop("trust_remote_code", null);

            if (custom_generate is not null && custom_generate is string)
            {
                // Get all `generate` arguments in a single variable. Custom functions are responsible for handling them:
                // they receive the same inputs as `generate`, with `model` instead of `this` and excluding the arguments to
                // trigger the custom generation. They can access to methods from `GenerationMixin` through `model`.
                string[] global_keys_to_exclude = ["this", "kwargs", "global_keys_to_exclude", "trust_remote_code", "custom_generate"];

                ////to do

                return null;  ////to do
            }

            // 0.b. If requested, switched to continuous batching generation
            if (kwargs.get<string>("cache_implementation") == "paged")
            {
                LogHelper.LogWarnning("Detected cache_implementation=paged: switching to continuous batching. You should consider using " +
                     "generate_batch directly instead.");

                // generate_batch expects a list of lists of ints, so we create it from the inputs or input_ids
                input_features = input_features is not null ? input_features : kwargs.get<torch.Tensor>("input_ids");

                if (input_features is null)
                {
                    throw new ValueError("inputs or input_ids must be provided for CB generation.");
                }

                dynamic inputs_array = null;

                if (input_features.dim() == 1)
                {
                    inputs_array = TorchHelper.GetFloatArray(input_features.unsqueeze(0).tolist());
                }
                else if (input_features.dim() == 2)
                {
                    inputs_array = TorchHelper.Get2DimensonArray<float>(input_features);
                }
                else
                {
                    throw new ValueError($"inputs must be a 1D or 2D tensor, got {input_features.dim()}");
                }

                // some arguments are not supported for continuous batching
                if (stopping_criteria is not null)
                {
                    throw new NotImplementedError($"stopping_criteria is not supported for continuous batching. Got {stopping_criteria}");
                }

                if (prefix_allowed_tokens_fn is not null)
                {
                    throw new NotImplementedError($"prefix_allowed_tokens_fn is not supported for continuous batching. Got {prefix_allowed_tokens_fn}");
                }

                if (assistant_model is not null)
                {
                    throw new NotImplementedError($"assistant_model is not supported for continuous batching. Got {assistant_model}");
                }

                if (streamer is not null)  // TODO: actually this could be supported
                {
                    throw new NotImplementedError($"streaming is not supported for continuous batching. Got {streamer}");
                }

                if (negative_prompt_ids is not null)
                {
                    throw new NotImplementedError($"negative_prompt_ids is not supported for continuous batching. Got {negative_prompt_ids}");
                }

                if (negative_prompt_attention_mask is not null)
                {
                    throw new NotImplementedError($"negative_prompt_attention_mask is not supported for continuous batching. Got {negative_prompt_attention_mask}");
                }

                // others are ignored
                if (synced_gpus is not null)
                {
                    LogHelper.LogWarnning($"synced_gpus is ignored for continuous batching. Got {synced_gpus}");
                }

                var num_beams = kwargs.get("num_beams", 1);

                if (num_beams > 1) // FIXME: remove this once CB supports num_beams (which is planned)
                {
                    LogHelper.LogWarnning($"num_beams is not supported for continuous batching yet. Got {num_beams}. ");
                }

                // switch to CB
                ////to do
            }

            // 1. Handle kwargs, `generation_config`, validate them and obtain generation mode
            Dictionary<string, dynamic> generation_mode_kwargs = this._extract_generation_mode_kwargs(custom_generate, synced_gpus, assistant_model, streamer, kwargs);

            // Check length values before updating the config with defaults. We'll use it later to define the final min/max length (# 6)
            var has_default_max_length = kwargs.get<long?>("max_length") is null
                && (generation_config is null || generation_config.max_length is null)
                && gmodel.model.generationMixin.generation_config.max_length is null;

            var has_default_min_length = kwargs.get<int?>("min_length") is null
                && (generation_config is null || generation_config.min_length is null)
                && gmodel.model.generationMixin.generation_config.min_length is null;

            Dictionary<string, dynamic> model_kwargs = null;

            (generation_config, model_kwargs) = this._prepare_generation_config(gmodel, generation_config, kwargs: kwargs);

            var generation_mode = generation_config.get_generation_mode(assistant_model);

            var deprecated_mode_repo = this._get_deprecated_gen_repo(generation_mode, trust_remote_code, custom_generate);

            if (custom_generate is Delegate d)
            {
                decoding_method = d.Method;
            }
            else if (deprecated_mode_repo is null)
            {
                // type() required to access the unbound class-level method
                decoding_method = MethodHelper.GetMethod(this.GetType(), generation.utils.generation_utils.GENERATION_MODES_MAPPING[generation_mode]);
            }

            this._validate_model_kwargs(gmodel, model_kwargs);
            this._validate_generation_mode(gmodel, generation_mode, generation_config, generation_mode_kwargs);

            // Deprecation-related step: set Hub repo for deprecated strategies.
            // NOTE: This must come after initializing generation_config, since we need it to determine if this is a deprecated mode.
            // It must also be before any preparation steps, since Hub repos expect to be loaded before preparation steps.
            // TODO joao, manuel: remove this in v4.62.0
            if (deprecated_mode_repo is not null)
            {
                kwargs["trust_remote_code"] = trust_remote_code;
                kwargs.update(generation_mode_kwargs);

                return this.generate(
                                    gmodel,
                                    input_features: input_features,
                                    generation_config: generation_config,
                                    logits_processor: logits_processor,
                                    stopping_criteria: stopping_criteria,
                                    prefix_allowed_tokens_fn: prefix_allowed_tokens_fn,
                                    assistant_model: assistant_model,
                                    negative_prompt_ids: negative_prompt_ids,
                                    negative_prompt_attention_mask: negative_prompt_attention_mask,
                                    custom_generate: deprecated_mode_repo,
                                    kwargs: kwargs);
            }

            // 2. Set generation parameters if not already defined
            logits_processor ??= new LogitsProcessorList();
            stopping_criteria ??= new StoppingCriteriaList();

            var accepts_attention_mask = MethodHelper.GetMethodParameterNames(gmodel.model.GetType(), "forward").Contains("attention_mask");
            var kwargs_has_attention_mask = model_kwargs.get<torch.Tensor>("attention_mask", null) is not null;

            // 3. Define model inputs
            torch.Tensor inputs_tensor = null;
            string model_input_name = null;

            (inputs_tensor, model_input_name, model_kwargs) = this._prepare_model_inputs(gmodel, input_features, generation_config.bos_token_id, model_kwargs);

            // Some generation modes (e.g. assisted) need `inputs_tensor` to rerun encoder.forward()
            if (MethodHelper.GetMethodParameterNames(decoding_method).Contains("inputs_tensor"))
            {
                generation_mode_kwargs["inputs_tensor"] = inputs_tensor;
            }

            long batch_size = inputs_tensor.shape[0];
            var device = inputs_tensor.device;

            this._prepare_special_tokens(gmodel, generation_config, kwargs_has_attention_mask, device: device, batch_size: batch_size);

            // decoder-only models must use left-padding for batched generation.
            if (!gmodel.config.is_encoder_decoder)
            {
                // If `input_ids` was given, check if the last id in any sequence is `pad_token_id`
                // Note: If using, `inputs_embeds` this check does not work, because we want to be more hands-off.
                if (generation_config._pad_token_tensor is not null && batch_size > 1 && inputs_tensor.shape.Length == 2)
                {
                    // When an attention mask is provided, use it to detect right-padding (more reliable than
                    // checking token ids, which can produce false positives when pad_token_id == eos_token_id
                    // or pad_token_id == bos_token_id, as is the case for Qwen3 and other models).
                    var attention_mask = model_kwargs.get<torch.Tensor>("attention_mask", null);
                    bool has_right_padding = false;

                    if (attention_mask is not null && attention_mask.shape.SequenceEqual(inputs_tensor.shape))
                    {
                        // Right-padding means there are zeros (masked positions) at the end of some sequences
                        has_right_padding = torch.any(attention_mask[TensorIndex.Colon, -1] == 0).item<bool>();
                    }
                    else
                    {
                        // Fallback: check if the last token is a pad token (original heuristic)
                        has_right_padding = (torch.sum(inputs_tensor[TensorIndex.Colon, -1] == generation_config._pad_token_tensor) > 0).item<bool>();
                    }

                    if (has_right_padding)
                    {
                        LogHelper.LogWarnning("A decoder-only architecture is being used, but right-padding was detected! For correct " +
                                              "generation results, please set `padding_side='left'` when initializing the tokenizer.");
                    }
                }
            }

            // 4. Define other model kwargs
            // decoder-only models with inputs_embeds forwarding must use caching (otherwise we can't detect whether we are
            // generating the first new token or not, and we only want to use the embeddings for the first new token)
            if (!gmodel.config.is_encoder_decoder && model_input_name == "inputs_embeds")
            {
                generation_config.use_cache = true;
            }

            if (!kwargs_has_attention_mask && !gmodel.config.is_encoder_decoder && accepts_attention_mask)
            {
                model_kwargs["attention_mask"] = this._prepare_attention_mask_for_generation(inputs_tensor, generation_config, model_kwargs);
            }
            else if (kwargs_has_attention_mask)
            {
                // TODO (joao): generalize this check with other types of inputs
                if (model_input_name == "input_ids" && model_kwargs["attention_mask"].shape.Length > 2)
                {
                    throw new ValueError("`attention_mask` passed to `generate` must be 2D.");
                }
            }

            var kwargs_has_position_ids = model_kwargs.get<torch.Tensor>("position_ids", null) is not null;
            var accepts_position_ids = MethodHelper.GetMethodParameterNames(gmodel.model.GetType(), "forward").Contains("position_ids");

            if (!kwargs_has_position_ids && accepts_position_ids && !gmodel.config.is_encoder_decoder)
            {
                model_kwargs["position_ids"] = this._prepare_position_ids_for_generation(inputs_tensor, model_kwargs);
            }

            if (gmodel.config.is_encoder_decoder && !model_kwargs.ContainsKey("encoder_outputs"))
            {
                // if model is encoder decoder encoder_outputs are created and added to `model_kwargs`
                model_kwargs = this._prepare_encoder_decoder_kwargs_for_generation(gmodel, inputs_tensor, model_input_name, generation_config, model_kwargs);
            }

            torch.Tensor input_ids = null;

            // 5. Prepare `input_ids` which will be used for auto-regressive generation
            if (gmodel.config.is_encoder_decoder)
            {
                (input_ids, model_kwargs) = this._prepare_decoder_input_ids_for_generation(gmodel, batch_size: batch_size,
                                                model_input_name: model_input_name,
                                                decoder_start_token_id: generation_config._decoder_start_token_tensor,
                                                device: inputs_tensor.device,
                                                model_kwargs: model_kwargs
                                            );
            }
            else
            {
                input_ids = model_input_name == "input_ids" ? inputs_tensor : model_kwargs.pop("input_ids");
            }

            // Expand inputs depending on the generation mode
            (input_ids, model_kwargs) = this._expand_inputs_for_generation(
                                            input_ids: input_ids,
                                            expand_size: Math.Max(generation_config.num_beams ?? 0, generation_config.num_return_sequences ?? 0),
                                            is_encoder_decoder: gmodel.config.is_encoder_decoder,
                                            model_kwargs: model_kwargs
                                        );

            if (generation_config.token_healing == true)
            {
                input_ids = this.heal_tokens(input_ids, generation_mode_kwargs.get<PreTrainedTokenizerBase>("tokenizer"));
            }

            if (streamer is not null)
            {
                streamer.put(input_ids.cpu());
            }

            // 6. Prepare `max_length` depending on other stopping criteria.
            var input_ids_length = input_ids.shape[1];

            generation_config = this._prepare_generated_length(gmodel,
                                    generation_config: generation_config,
                                    has_default_max_length: has_default_max_length,
                                    has_default_min_length: has_default_min_length,
                                    model_input_name: model_input_name,
                                    inputs_tensor: inputs_tensor,
                                    input_ids_length: input_ids_length
                                );

            // If the model supports `logits_to_keep` in forward(), set it to 1 to avoid computing the whole
            // logit matrix. This can save a lot of memory during the first forward pass. Note that assisted decoding
            // dynamically overrides this value as it can need more than the last token logits
            if (this._supports_logits_to_keep(gmodel) && !model_kwargs.ContainsKey("logits_to_keep"))
            {
                model_kwargs["logits_to_keep"] = 1;
            }

            this._validate_generated_length(gmodel, generation_config, input_ids_length, has_default_max_length);

            // 7. Prepare the cache.
            // - `model_kwargs` may be updated in place with a cache as defined by the parameters in `generation_config`.
            // - different models have a different cache name expected by the model (default = "past_key_values")
            // - `max_length`, prepared above, is used to determine the maximum cache length
            var max_cache_length = generation_config.max_length - 1;

            if (inputs_tensor.shape[1] != input_ids_length
                && model_input_name == "inputs_embeds"
                && !gmodel.config.is_encoder_decoder)
            {
                max_cache_length += inputs_tensor.shape[1];
            }

            this._prepare_cache_for_generation(gmodel, generation_config, generation_mode, batch_size, max_cache_length, model_kwargs);

            if (gmodel.model.device.type != input_ids.device.type)
            {
                LogHelper.LogWarnning("You are calling .generate() with the `input_ids` being on a device type different" +
                                      $" than your model's device. `input_ids` is on {input_ids.device.type}, whereas the model" +
                                      $" is on {gmodel.device.type}. You may experience unexpected behaviors or slower generation." +
                                      " Please make sure that you have put `input_ids` to the" +
                                      $" correct device by calling for example input_ids = input_ids.to('{gmodel.device.type}') before" +
                                      " running `.generate()`.");
            }

            // 8. Prepare logits processors and stopping criteria
            var prepared_logits_processor = this._get_logits_processor(gmodel,
                                            generation_config: generation_config,
                                            input_ids_seq_length: input_ids_length,
                                            encoder_input_ids: inputs_tensor,
                                            prefix_allowed_tokens_fn: prefix_allowed_tokens_fn,
                                            logits_processor: logits_processor,
                                            device: inputs_tensor.device,
                                            model_kwargs: model_kwargs,
                                            negative_prompt_ids: negative_prompt_ids,
                                            negative_prompt_attention_mask: negative_prompt_attention_mask
                                        );

            var prepared_stopping_criteria = this._get_stopping_criteria(gmodel,
                                               generation_config: generation_config,
                                               stopping_criteria: stopping_criteria,
                                               tokenizer: generation_mode_kwargs.get<PreTrainedTokenizerBase>("tokenizer")
                                           );

            // Set model_kwargs `use_cache` so we can use it later in forward runs
            model_kwargs["use_cache"] = generation_config.use_cache;

            // 9. Call generation mode
            model_kwargs.update(generation_mode_kwargs);

            var args = new Dictionary<string, dynamic>()
            {
                {"gmodel", gmodel },
                {"input_ids", input_ids},
                {"logits_processor" , prepared_logits_processor },
                {"stopping_criteria" , prepared_stopping_criteria },
                {"generation_config" , generation_config },
                {"synced_gpus", generation_mode_kwargs.get<bool>("synced_gpus", false)},
                {"model_kwargs", model_kwargs }
            };

            var result = MethodHelper.Invoke(decoding_method, this, args);

            return result;
        }

        private StoppingCriteriaList _get_stopping_criteria(GenerativePreTrainedModel gmodel, GenerationConfig generation_config, StoppingCriteriaList stopping_criteria,
                                                            PreTrainedTokenizerBase tokenizer = null)
        {
            var criteria = new StoppingCriteriaList();

            if (generation_config.max_length is not null)
            {
                var max_position_embeddings = gmodel.config.getattr<long?>("max_position_embeddings", null);

                criteria.Add(new MaxLengthCriteria(max_length: generation_config.max_length ?? 0, max_position_embeddings: max_position_embeddings));
            }

            if (generation_config.max_time is not null)
            {
                criteria.Add(new MaxTimeCriteria(max_time: generation_config.max_time ?? 0));
            }

            if (generation_config.stop_strings is not null)
            {
                if (tokenizer is null)
                {
                    throw new ValueError("There are one or more stop strings, either in the arguments to `generate` or in the " +
                                        "model's generation config, but we could not locate a tokenizer. When generating with " +
                                        "stop strings, you must pass the model's tokenizer to the `tokenizer` argument of `generate`.");
                }

                criteria.Add(new StopStringCriteria(stop_strings: generation_config.stop_strings, tokenizer: tokenizer));
            }

            if (generation_config._eos_token_tensor is not null)
            {
                criteria.Add(new EosTokenCriteria(eos_token_id: generation_config._eos_token_tensor));
            }

            if (generation_config.is_assistant == true
                && generation_config.assistant_confidence_threshold is not null
                && generation_config.assistant_confidence_threshold > 0)
            {
                criteria.Add(new ConfidenceCriteria(assistant_confidence_threshold: generation_config.assistant_confidence_threshold ?? 0));
            }

            criteria = this._merge_criteria_processor_list(criteria, stopping_criteria);

            return criteria;
        }

        /// <summary>
        /// This class returns a [`LogitsProcessorList`] list object that contains all relevant [`LogitsProcessor`]
        /// instances used to modify the scores of the language model head.
        /// </summary>
        /// <param name="gmodel"></param>
        /// <param name="generation_config"></param>
        /// <param name="input_ids_seq_length"></param>
        /// <param name="encoder_input_ids"></param>
        /// <param name="prefix_allowed_tokens_fn"></param>
        /// <param name="logits_processor"></param>
        /// <param name="device"></param>
        /// <param name="negative_prompt_ids"></param>
        /// <param name="negative_prompt_attention_mask"></param>
        /// <param name="model_kwargs"></param>
        /// <returns></returns>
        private LogitsProcessorList _get_logits_processor(GenerativePreTrainedModel gmodel, GenerationConfig generation_config, long? input_ids_seq_length = null,
                                                         torch.Tensor encoder_input_ids = null, Func<int, torch.Tensor, List<int>> prefix_allowed_tokens_fn = null,
                                                         LogitsProcessorList logits_processor = null, Device device = null, torch.Tensor negative_prompt_ids = null,
                                                         torch.Tensor negative_prompt_attention_mask = null, Dictionary<string, dynamic> model_kwargs = null)
        {
            // instantiate processors list
            var processors = new LogitsProcessorList();

            if (logits_processor is null)
            {
                logits_processor = new LogitsProcessorList();
            }

            if (generation_config.guidance_scale is not null && generation_config.guidance_scale != 1)
            {
                processors.Add(new UnbatchedClassifierFreeGuidanceLogitsProcessor(
                        generation_config.guidance_scale ?? 0,
                        gmodel.model,
                        unconditional_ids: negative_prompt_ids,
                        unconditional_attention_mask: negative_prompt_attention_mask,
                        use_cache: generation_config.use_cache ?? true
                    )
                );
            }

            if (generation_config.sequence_bias is not null)
            {
                processors.Add(new SequenceBiasLogitsProcessor(sequence_bias: generation_config.sequence_bias));
            }

            if (generation_config.encoder_repetition_penalty is not null
                && generation_config.encoder_repetition_penalty != 1.0f)
            {
                if (encoder_input_ids is not null && encoder_input_ids.shape.Length == 2)
                {
                    processors.Add(new EncoderRepetitionPenaltyLogitsProcessor(
                        penalty: generation_config.encoder_repetition_penalty ?? 0,
                        encoder_input_ids: encoder_input_ids
                    ));
                }
                else
                {
                    LogHelper.LogWarnning("Passing `encoder_repetition_penalty` requires some form of `input_ids` to be passed to " +
                                          "`generate`, ignoring the argument.");
                }
            }

            if (generation_config.repetition_penalty is not null && generation_config.repetition_penalty != 1.0f)
            {
                processors.Add(new RepetitionPenaltyLogitsProcessor(penalty: generation_config.repetition_penalty ?? 0));

                if (!gmodel.config.is_encoder_decoder && (input_ids_seq_length is null || input_ids_seq_length == 0))
                {
                    LogHelper.LogWarnning("Passing `repetition_penalty` with `inputs_embeds` and without `input_ids` to `generate` will " +
                                          "apply the penalty only to newly generated tokens, not to the prompt.");
                }
            }

            if (generation_config.no_repeat_ngram_size is not null && generation_config.no_repeat_ngram_size > 0)
            {
                processors.Add(new NoRepeatNGramLogitsProcessor(generation_config.no_repeat_ngram_size ?? 0));

                if (!gmodel.config.is_encoder_decoder && (input_ids_seq_length is null || input_ids_seq_length == 0))
                {
                    LogHelper.LogWarnning("Passing `no_repeat_ngram_size` with `inputs_embeds` and without `input_ids` to `generate` will " +
                                          "apply n-gram constraints only to newly generated tokens, not to the prompt.");
                }
            }

            if (generation_config.encoder_no_repeat_ngram_size is not null
                && generation_config.encoder_no_repeat_ngram_size > 0)
            {
                if (encoder_input_ids is not null && encoder_input_ids.shape.Length == 2)
                {
                    processors.Add(new EncoderNoRepeatNGramLogitsProcessor(generation_config.encoder_no_repeat_ngram_size ?? 0, encoder_input_ids));
                }
                else
                {
                    LogHelper.LogWarnning("Passing `encoder_no_repeat_ngram_size` requires some form of `input_ids` to be passed to " +
                                          "`generate`, ignoring the argument.");
                }
            }

            if (generation_config.bad_words_ids is not null)
            {
                processors.Add(new NoBadWordsLogitsProcessor(generation_config.bad_words_ids, generation_config._eos_token_tensor));
            }

            if (generation_config.min_length is not null
                && generation_config.getattr<torch.Tensor>("_eos_token_tensor", null) is not null
                && generation_config.min_length > 0)
            {
                processors.Add(new MinLengthLogitsProcessor(generation_config.min_length ?? 0, generation_config._eos_token_tensor, device: device));
            }

            if (generation_config.min_new_tokens is not null
                && generation_config.getattr<torch.Tensor>("_eos_token_tensor", null) is not null
                && generation_config.min_new_tokens > 0)
            {
                processors.Add(new MinNewTokensLengthLogitsProcessor(input_ids_seq_length ?? 0, generation_config.min_new_tokens ?? 0, generation_config._eos_token_tensor, device: device));
            }

            if (prefix_allowed_tokens_fn is not null)
            {
                processors.Add(new PrefixConstrainedLogitsProcessor(prefix_allowed_tokens_fn, generation_config.num_beams ?? 0));
            }

            if (generation_config.forced_bos_token_id is not null)
            {
                processors.Add(new ForcedBOSTokenLogitsProcessor(generation_config.forced_bos_token_id ?? 0));
            }

            if (generation_config.forced_eos_token_id is not null)
            {
                processors.Add(new ForcedEOSTokenLogitsProcessor(generation_config.max_length ?? 0, generation_config.forced_eos_token_id, device: device));
            }

            if (generation_config.remove_invalid_values is true)
            {
                processors.Add(new InfNanRemoveLogitsProcessor());
            }

            if (generation_config.exponential_decay_length_penalty is not null)
            {
                processors.Add(new ExponentialDecayLengthPenalty(generation_config.exponential_decay_length_penalty.Value, generation_config._eos_token_tensor, input_ids_seq_length ?? 0));
            }

            if (generation_config.suppress_tokens is not null)
            {
                processors.Add(new SuppressTokensLogitsProcessor(generation_config.suppress_tokens, device: device));
            }

            if (generation_config.begin_suppress_tokens is not null)
            {
                var begin_index = input_ids_seq_length;
                begin_index = (input_ids_seq_length > 1 || generation_config.forced_bos_token_id is null) ? begin_index : begin_index;

                processors.Add(new SuppressTokensAtBeginLogitsProcessor(generation_config.begin_suppress_tokens, begin_index, device: device));
            }

            // TODO (joao): find a strategy to specify the order of the processors
            processors = this._merge_criteria_processor_list(processors, logits_processor);

            // Processors previously known as `LogitsWarpers`, only applied with sampling strategies
            if (generation_config.do_sample == true)
            {
                int min_tokens_to_keep = 0;

                // In beam methods, we need to keep at least one non-eos token to explore continuations that might have a
                // better score (i.e. keep len(list(generation_config._eos_token_tensor)) + 1)
                if (generation_config.num_beams is not null && generation_config.num_beams > 1)
                {
                    if (ObjectHelper.IsList(generation_config._eos_token_tensor))
                    {
                        min_tokens_to_keep = generation_config._eos_token_tensor.Count + 1;
                    }
                    else if (generation_config._eos_token_tensor is torch.Tensor)
                    {
                        min_tokens_to_keep = generation_config._eos_token_tensor.shape[0] + 1;
                    }
                    else
                    {
                        min_tokens_to_keep = 2;
                    }
                }
                else
                {
                    min_tokens_to_keep = 1;
                }

                // the following idea is largely copied from this PR: https://github.com/huggingface/transformers/pull/5420/files
                // all samplers can be found in `generation_utils_samplers.py`
                if (generation_config.temperature is not null && generation_config.temperature != 1.0)
                {
                    processors.Add(new TemperatureLogitsWarper(generation_config.temperature ?? 0));
                }

                if (generation_config.top_h is not null)
                {
                    processors.Add(new TopHLogitsWarper(top_h: generation_config.top_h ?? 0));
                }

                if (generation_config.top_k is not null && generation_config.top_k != 0)
                {
                    processors.Add(new TopKLogitsWarper(top_k: generation_config.top_k ?? 0, min_tokens_to_keep: min_tokens_to_keep));
                }

                if (generation_config.top_p is not null && generation_config.top_p < 1.0)
                {
                    processors.Add(new TopPLogitsWarper(top_p: generation_config.top_p ?? 0, min_tokens_to_keep: min_tokens_to_keep));
                }

                if (generation_config.min_p is not null)
                {
                    // Applied after temperature scaling (see https://github.com/ggerganov/llama.cpp/pull/3841#issuecomment-2073826084)
                    processors.Add(new MinPLogitsWarper(min_p: generation_config.min_p ?? 0, min_tokens_to_keep: min_tokens_to_keep));
                }

                if (generation_config.typical_p is not null && generation_config.typical_p < 1.0)
                {
                    processors.Add(new TypicalLogitsWarper(mass: generation_config.typical_p ?? 0, min_tokens_to_keep: min_tokens_to_keep));
                }

                if (generation_config.epsilon_cutoff is not null && generation_config.epsilon_cutoff > 0.0 && generation_config.epsilon_cutoff < 1.0)
                {
                    processors.Add(new EpsilonLogitsWarper(epsilon: generation_config.epsilon_cutoff ?? 0, min_tokens_to_keep: min_tokens_to_keep));
                }

                if (generation_config.eta_cutoff is not null && generation_config.eta_cutoff > 0.0 && generation_config.eta_cutoff < 1.0)
                {
                    processors.Add(new EtaLogitsWarper(epsilon: generation_config.eta_cutoff ?? 0, min_tokens_to_keep: min_tokens_to_keep, device: device));
                }
            }

            // Watermarking should be after all logits processing is finished (see #34630)
            if (generation_config.watermarking_config is not null)
            {
                processors.Add(generation_config.watermarking_config.construct_processor(gmodel.config.get_text_config().vocab_size, device)); ////to do
            }

            // `LogitNormalization` should always be the last logit processor, when present
            if (generation_config.renormalize_logits is true)
            {
                processors.Add(new LogitNormalization());
            }

            return processors;
        }

        /// <summary>
        /// Merge user-defined processors/criteria with the ones instantiated inside `generate`. In case the same
        /// processor/criteria is present on both lists, use the user-defined one.
        /// </summary>
        /// <param name="default_list"></param>
        /// <param name="custom_list"></param>
        /// <returns></returns>
        private dynamic _merge_criteria_processor_list(dynamic default_list, dynamic custom_list)
        {
            if (custom_list.Count == 0)
            {
                return default_list;
            }

            var instance = Activator.CreateInstance(default_list.GetType());
            dynamic final_list = null;

            if (default_list is LogitsProcessorList)
            {
                final_list = instance as LogitsProcessorList;
            }
            else if (default_list is StoppingCriteriaList)
            {
                final_list = instance as StoppingCriteriaList;
            }

            foreach (var @default in default_list)
            {
                var using_custom = false;

                foreach (var custom in custom_list)
                {
                    if (custom.GetType() == @default.GetType())
                    {
                        var object_type = custom is StoppingCriteria ? "stopping criteria" : "logits processor";

                        LogHelper.LogWarnning($"A custom {object_type} of type {custom.GetName()} has been passed to `.generate()`, but it " +
                                              $"was also created in `.generate()`, given its parameterization. The custom {custom.GetName()} " +
                                              $"will take precedence. Please check the docstring of {custom.GetName()} to see related " +
                                              "`.generate()` flags.");

                        final_list.Add(custom);
                        using_custom = true;
                        break;
                    }
                }

                if (!using_custom)
                {
                    final_list.Add(@default);
                }
            }

            foreach (var custom in custom_list)
            {
                if (final_list.Contains(custom))
                {
                    final_list.Add(custom);
                }
            }

            return final_list;
        }

        /// <summary>
        /// Prepares the cache for generation (if applicable), given `generate`'s parameterization. If a cache is
        /// instantiated, writes it to `model_kwargs`, under the name expected by the model.
        /// </summary>
        /// <param name="gmodel"></param>
        /// <param name="generation_config"></param>
        /// <param name="generation_mode"></param>
        /// <param name="batch_size"></param>
        /// <param name="max_cache_length"></param>
        /// <param name="model_kwargs"></param>
        /// <returns></returns>
        private void _prepare_cache_for_generation(GenerativePreTrainedModel gmodel, GenerationConfig generation_config, string generation_mode,
                                                   long batch_size, long? max_cache_length, Dictionary<string, dynamic> model_kwargs)
        {
            // TODO @raushan, unify cache arg naming for all models
            var is_linear_attn_cache = this.GetName().ToLower().Contains("mamba");
            var cache_name = !is_linear_attn_cache ? "past_key_values" : "cache_params";

            // Quick escape route 1: if the user specifies a cache, we only need to check for conflicting `generate` arguments
            var user_defined_cache = model_kwargs.get<dynamic>(cache_name);

            if (user_defined_cache is not null)
            {
                if (generation_config.cache_implementation is not null)
                {
                    throw new ValueError($"Passing both `cache_implementation` (used to initialize certain caches) and `{cache_name}` (a " +
                                        "Cache object) is unsupported. Please use only one of the two.");
                }

                if (ObjectHelper.IsListOrTuple(user_defined_cache))
                {
                    throw new ValueError("Passing a tuple of `past_key_values` is not supported anymore. Please use a `Cache` instance.");
                }

                // Marks the cache has user-defined for generate later on
                user_defined_cache._is_user_defined = true;

                return;
            }

            // Quick escape route 2: if the user specifies no cache is to be used. (conflicting arguments are handled in
            // `generation_config.validate()`)
            if (generation_config.use_cache is false)
            {
                return;
            }

            // Quick escape route 3: model that supply it in `prepare_inputs_for_generation` (mamba, zamba, ...)
            if (!this._supports_default_dynamic_cache(gmodel.GetType()))
            {
                if (generation_config.cache_implementation is not null)
                {
                    LogHelper.LogWarnning("This model does not support `Cache` instances. `cache_implementation` (set to " +
                                          $"{generation_config.cache_implementation}) will be ignored.");
                }

                return;
            }

            // Otherwise we NEED to prepare a cache, based on `generation_config.cache_implementation`
            var dynamic_cache_kwargs = new Dictionary<string, dynamic>() { { "config", gmodel.config.get_text_config(decoder: true) } };

            if (generation_config.cache_implementation == "offloaded")
            {
                dynamic_cache_kwargs["offloading"] = true;
            }

            Func<Dictionary<string, dynamic>, DynamicCache> getDynamicCache = (dict) =>
            {
                return new DynamicCache(ddp_cache_data: dict.get<List<torch.Tensor>>("ddp_cache_data")
                    , config: dict.get<PreTrainedConfig>("config")
                    , offloading: dict.get<bool>("offloading", false)
                    , offload_only_non_sliding: dict.get<bool>("offload_only_non_sliding", false)
                    );
            };

            if (generation.ConfigurationUtils.ALL_STATIC_CACHE_IMPLEMENTATIONS.Contains(generation_config.cache_implementation))
            {
                if (generation.ConfigurationUtils.DEPRECATED_STATIC_CACHE_IMPLEMENTATIONS.Contains(generation_config.cache_implementation))
                {
                    LogHelper.LogWarnning($"Using `cache_implementation='{generation_config.cache_implementation}' is deprecated " +
                    $"and will be removed in v5.13. Please only use one of {generation.ConfigurationUtils.STATIC_CACHE_IMPLEMENTATIONS.ToFridenlyString()}, " +
                    "and the layer structure will be inferred automatically.");
                }

                // `max_cache_len` lets the static cache be sized for the worst case across calls, so that later calls
                // with a longer prompt or a larger `max_new_tokens` (up to that ceiling) reuse the same cache instead of
                // triggering a reallocation (and a `torch.compile` recompilation). Without it, the cache is sized to the
                // current call's `max_length` only. See #46424.
                if (generation_config.max_cache_len is not null)
                {
                    max_cache_length = (long)Math.Max(max_cache_length ?? 0, generation_config.max_cache_len ?? 0);
                }

                var cache_batch_size = Math.Max(generation_config.num_beams ?? 0, generation_config.num_return_sequences ?? 0) * batch_size;

                model_kwargs[cache_name] = this._prepare_static_cache(gmodel,
                                            cache_implementation: generation_config.cache_implementation,
                                            batch_size: cache_batch_size,
                                            max_cache_len: max_cache_length,
                                            prefill_chunk_size: generation_config.prefill_chunk_size,
                                            model_kwargs: model_kwargs
                                        );
            }
            else if (generation_config.cache_implementation == "quantized")
            {
                if (gmodel.config.is_encoder_decoder || !this._supports_default_dynamic_cache(gmodel.GetType()))
                {
                    throw new ValueError("This model does not support the quantized cache. If you want your model to support quantized " +
                                         "cache, please open an issue and tag @zucchini-nlp.");
                }

                var cache_config = generation_config.cache_config is not null ? generation_config.cache_config : new Dictionary<string, dynamic>();
                cache_config.setdefault("config", gmodel.config.get_text_config(decoder: true));
                var backend = cache_config.pop("backend", "quanto");

                model_kwargs[cache_name] = new QuantizedCache(backend: backend, config: cache_config.get<PreTrainedConfig>("config", null),
                    nbits: cache_config.get<int>("nbits", 4),
                    axis_key: cache_config.get<int>("axis_key", 0),
                    axis_value: cache_config.get<int>("axis_value", 0),
                    q_group_size: cache_config.get<int>("q_group_size", 64),
                    residual_length: cache_config.get<int>("residual_length", 128)
                    );
            }
            // i.e. `cache_implementation` in [None, "dynamic", "offloaded"]
            else
            {
                model_kwargs[cache_name] = getDynamicCache(dynamic_cache_kwargs);
            }

            if (gmodel.config.is_encoder_decoder
                && model_kwargs.ContainsKey(cache_name)
                && !(model_kwargs[cache_name] is EncoderDecoderCache))
            {
                model_kwargs[cache_name] = new EncoderDecoderCache(
                    [model_kwargs[cache_name],  // this-attention cache
                    getDynamicCache(dynamic_cache_kwargs)]  // cross-attention cache
                    );
            }

            // If we just created a cache for an assistant model, mark it for past recording, as we will need to rollback it
            if (generation_config.is_assistant == true)
            {
                model_kwargs[cache_name].activate_past_recording();
            }
        }

        /// <summary>
        /// Create a static cache for `generate`. To avoid recompilation, the new cache will use the maximum between the current
        /// `max_cache_len` and the potential previous value of `max_cache_len`, if there was some previous `generate` calls with
        /// static cache.
        /// </summary>
        /// <param name="gmodel"></param>
        /// <param name="cache_implementation"></param>
        /// <param name="batch_size"></param>
        /// <param name="max_cache_len"></param>
        /// <param name="prefill_chunk_size"></param>
        /// <param name="model_kwargs"></param>
        /// <returns></returns>
        private Cache _prepare_static_cache(GenerativePreTrainedModel gmodel, string cache_implementation, long batch_size, long? max_cache_len,
                                            int? prefill_chunk_size, Dictionary<string, dynamic> model_kwargs)
        {
            var offload_cache = cache_implementation.Contains("offloaded");
            var previous_max_len = gmodel._previous_max_cache_length ?? -1;
            var effective_length = Math.Max(max_cache_len ?? 0, previous_max_len);

            var self_attention_cache_kwargs = new Dictionary<string, dynamic>()
            {
                { "config", gmodel.config.get_text_config(decoder: true) },
                { "max_cache_len", effective_length },
                { "offloading", offload_cache }
            };

            Cache cache = new StaticCache(self_attention_cache_kwargs["config"], self_attention_cache_kwargs["max_cache_len"], self_attention_cache_kwargs["offloading"]);

            if (gmodel.config.is_encoder_decoder)
            {
                var cross_attention_cache_kwargs = new Dictionary<string, dynamic>()
                {
                    {"config", gmodel.config.get_text_config(decoder : true) },
                    {"max_cache_len", model_kwargs["encoder_outputs"][0].shape[1]},
                    {"offloading", offload_cache}
                };

                cache = new EncoderDecoderCache(new List<dynamic>() { cache, new StaticCache(cross_attention_cache_kwargs["config"], cross_attention_cache_kwargs["max_cache_len"], cross_attention_cache_kwargs["offloading"]) });
            }
            else if (prefill_chunk_size is not null)
            {
                // Chunked prefill compiles the prefill, so eagerly init the fresh cache to avoid a recompile next call
                // (#46421). Skipped (-> lazy init) when it can't be initialized on a single device.
                var init_shape = this._get_static_cache_init_shape(gmodel);

                if (init_shape is not null)
                {
                    var (num_heads, head_dim) = init_shape.Value;

                    cache.early_initialization(
                            batch_size: batch_size,
                            num_heads: num_heads,
                            head_dim: head_dim,
                            dtype: gmodel.dtype ?? ScalarType.Float32,
                            device: gmodel.device
                        );
                }
            }

            // Set the current length on the current model, to avoid recompilation later if we can
            gmodel._previous_max_cache_length = effective_length;

            return cache;
        }

        /// <summary>
        /// Returns the per-rank `(num_heads, head_dim)` to eagerly initialize a `StaticCache`, with the head count sharded
        /// for tensor parallelism. Returns `None` when the cache cannot be early initialized.
        /// </summary>
        /// <param name="gmodel"></param>
        /// <returns></returns>
        private (long, long)? _get_static_cache_init_shape(GenerativePreTrainedModel gmodel)
        {
            if (gmodel.hf_device_map.Values.Count > 1)
            {
                // The model layers are on different devices
                return null;
            }

            var text_config = gmodel.config.get_text_config(decoder: true);
            var tp_size = gmodel.getattr<dynamic>("_tp_size", null) ?? 1;

            var num_key_value_heads = text_config.getattr<dynamic>("num_key_value_heads", null) ?? text_config.getattr<dynamic>("num_attention_heads");

            if (num_key_value_heads % tp_size != 0)
            {
                // The model cannot be evenly sharded by head
                return null;
            }

            if (text_config.getattr<dynamic>("qk_head_dim", null) is not null)
            {
                // MLA models have distinct key (`qk_head_dim`) and value (`v_head_dim`) sizes.
                return null;
            }

            var head_dim = text_config.getattr<dynamic>("head_dim", null) ?? Math.Floor(text_config.hidden_size * 1.0 / text_config.getattr<dynamic>("num_attention_heads"));

            return ((long)Math.Floor(num_key_value_heads * 1.0 / tp_size), head_dim);
        }

        /// <summary>
        /// Return `True` if current model can use a `DynamicCache` instance when initializing the `past_key_values`.
        /// </summary>
        /// <param name="cls"></param>
        /// <returns></returns>
        private bool _supports_default_dynamic_cache(Type cls)
        {
            // NOTE: remove xlnet/reformer when the models are deprecated, non-standard model architecture/cache name
            string[] unsupported_model_names = ["reformer", "minimax", "xlnet", "rwkv", "xlstm"];

            // The "minimax" exclusion targets the original linear-attention MiniMax (custom cache); the later
            // MiniMax M2 / M3 are standard attention models that use the regular Dynamic/Static caches.
            var name = cls.Name.ToLower();

            return name.Contains("minimaxm2") || name.Contains("minimaxm3") || unsupported_model_names.All(unsupported_name => !name.Contains(unsupported_name));
        }

        /// <summary>
        /// Performs validation related to the resulting generated length
        /// </summary>
        /// <param name="gmodel"></param>
        /// <param name="generation_config"></param>
        /// <param name="input_ids_length"></param>
        /// <param name="has_default_max_length"></param>
        private void _validate_generated_length(GenerativePreTrainedModel gmodel, GenerationConfig generation_config, long input_ids_length, bool has_default_max_length)
        {
            // 1. Max length warnings related to poor parameterization
            if (has_default_max_length && generation_config.max_new_tokens is null)
            {
                // 20 is the default max_length of the generation config
                LogHelper.LogWarnning($"Using the model-agnostic default `max_length` (={generation_config.max_length}) to control the " +
                                      "generation length. We recommend setting `max_new_tokens` to control the maximum length of the " +
                                      "generation.");
            }

            if (input_ids_length >= generation_config.max_length)
            {
                var input_ids_string = gmodel.config.is_encoder_decoder ? "decoder_input_ids" : "input_ids";

                throw new ValueError($"Input length of {input_ids_string} is {input_ids_length}, but `max_length` is set to" +
                                     $" {generation_config.max_length}. This can lead to unexpected behavior. You should consider" +
                                     " increasing `max_length` or, better yet, setting `max_new_tokens`.");
            }

            // 2. Min length warnings due to unfeasible parameter combinations
            var min_length_error_suffix = " Generation will stop at the defined maximum length. You should decrease the minimum length and/or " +
                                          "increase the maximum length.";

            if (has_default_max_length)
            {
                min_length_error_suffix += $" Note that `max_length` is set to {generation_config.max_length}, its default value.";
            }

            if (generation_config.min_length is not null && generation_config.min_length > generation_config.max_length)
            {
                LogHelper.LogWarnning($"Unfeasible length constraints: `min_length` ({generation_config.min_length}) is larger than" +
                                      $" the maximum possible length ({generation_config.max_length})." + min_length_error_suffix);
            }

            if (generation_config.min_new_tokens is not null)
            {
                var min_length = generation_config.min_new_tokens + input_ids_length;

                if (min_length > generation_config.max_length)
                {
                    LogHelper.LogWarnning($"Unfeasible length constraints: `min_new_tokens` ({generation_config.min_new_tokens}), when " +
                                          $"added to the prompt length ({input_ids_length}), is larger than" +
                                          $" the maximum possible length ({generation_config.max_length})." + min_length_error_suffix);
                }
            }
        }

        /// <summary>
        /// Return True if the current model supports the keyword argument `logits_to_keep` in forward()
        /// to save memory. Checking it in this way allows to avoid using a new model attribute.
        /// </summary>
        /// <param name="gmodel"></param>
        /// <returns></returns>
        private bool _supports_logits_to_keep(GenerativePreTrainedModel gmodel)
        {
            return MethodHelper.GetMethodParameterNames(gmodel.model.GetType(), "forward").Contains("logits_to_keep");
        }

        /// <summary>
        /// Prepared max and min length in generation configs to avoid clashes between similar attributes
        /// </summary>
        /// <param name="gmodel"></param>
        /// <param name="generation_config"></param>
        /// <param name="has_default_max_length"></param>
        /// <param name="has_default_min_length"></param>
        /// <param name="model_input_name"></param>
        /// <param name="input_ids_length"></param>
        /// <param name="inputs_tensor"></param>
        /// <returns></returns>
        private GenerationConfig _prepare_generated_length(GenerativePreTrainedModel gmodel,
                                                           GenerationConfig generation_config,
                                                           bool has_default_max_length,
                                                           bool has_default_min_length,
                                                           string model_input_name,
                                                           long input_ids_length,
                                                           torch.Tensor inputs_tensor)
        {
            if (generation_config.max_new_tokens is not null)
            {
                if (!has_default_max_length && generation_config.max_length is not null)
                {
                    LogHelper.LogWarnning($"Both `max_new_tokens` (={generation_config.max_new_tokens}) and `max_length`(=" +
                                          $"{generation_config.max_length}) seem to have been set. `max_new_tokens` will take precedence. " +
                                          "Please refer to the documentation for more information. " +
                                          "(https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)");
                }

                generation_config.max_length = generation_config.max_new_tokens + input_ids_length;
            }
            // If both `inputs_embeds` and `input_ids` are passed, we correct length with `inputs_tensor.shape`
            // We need to get max_length = inputs_embeds_len + max_new_tokens
            else if (model_input_name == "inputs_embeds"
                    && input_ids_length != inputs_tensor.shape[1]
                    && !gmodel.config.is_encoder_decoder
                    && !has_default_max_length)
            {
                generation_config.max_length -= inputs_tensor.shape[1];
            }
            else if (has_default_max_length)  // by default let's always generate 20 new tokens
            {
                generation_config.max_length = generation_config.max_length + input_ids_length;
                var max_position_embeddings = gmodel.config.getattr<long?>("max_position_embeddings", null);

                if (max_position_embeddings is not null)
                {
                    generation_config.max_length = Math.Min(generation_config.max_length.Value, max_position_embeddings.Value);
                }
            }

            // same for min length
            if (generation_config.min_new_tokens is not null)
            {
                if (!has_default_min_length)
                {
                    LogHelper.LogWarnning($"Both `min_new_tokens` (={generation_config.min_new_tokens}) and `min_length`(=" +
                                          $"{generation_config.min_length}) seem to have been set. `min_new_tokens` will take precedence. " +
                                          "Please refer to the documentation for more information. " +
                                          "(https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)");
                }

                generation_config.min_length = generation_config.min_new_tokens + input_ids_length;
            }
            else if (model_input_name == "inputs_embeds"
                    && input_ids_length != inputs_tensor.shape[1]
                    && !gmodel.config.is_encoder_decoder)
            {
                generation_config.min_length = Math.Max(generation_config.min_length.Value - inputs_tensor.shape[1], 0);
            }

            return generation_config;
        }

        /// <summary>
        /// Generates sequences of token ids for models with a language modeling head.
        /// </summary>
        /// <param name="input_ids"></param>
        /// <param name="tokenizer"></param>
        /// <returns></returns>
        public torch.Tensor heal_tokens(torch.Tensor input_ids, PreTrainedTokenizerBase tokenizer = null)
        {
            if (tokenizer is null)
            {
                throw new ValueError(" When generating with token healing, you must pass the model's tokenizer to the `tokenizer` " +
                                     "argument of `generate`.");
            }

            var (bos_token_id, pad_token_id) = (tokenizer.bos_token_id, tokenizer.pad_token_id);

            MethodInfo methodInfo = MethodHelper.GetMethod(tokenizer.GetType(), "getVocab");

            List<dynamic> vocab = methodInfo.Invoke(tokenizer, []) as List<dynamic>;

            var vocab_trie = new ExtensionsTrie(vocab);

            generation_config = new GenerationConfig() { max_new_tokens = 1, pad_token_id = pad_token_id };

            // assumption: leading/trailing whitespace is not meaningful, so the prompts are
            // stripped before re-tokenizing to desensitize generation to whitespace artefacts
            List<string> prompts = tokenizer.decode(input_ids, skip_special_tokens: true).Select(p => (p as string).Trim()).ToList();

            input_ids = tokenizer.call(prompts, return_tensors: "pt", padding: true).input_ids.to(input_ids.device);

            // replace bos with pad to not condition healing on it
            input_ids = torch.where(input_ids == bos_token_id, pad_token_id, input_ids);

            // the latter code assumes the input_ids is not empty, input_id has to be checked if contains elements
            if (input_ids.numel() == 0)
            {
                return input_ids;
            }

            var tail_ids = TorchHelper.GetInt32Array(input_ids[TensorIndex.Colon, -1].tolist());
            List<string> tail_toks = null;

            // tail tokens are used for a prefix search, thus, whitespaces are replaced with
            // their tokenization (e.g. 'Ġ') to enable search for tokens prefixed with a whitespace
            var tokenIds = tokenizer.convert_tokens_to_ids([" "]);

            if (tokenIds is not null)
            {
                var space_tok = tokenIds[0];
                tail_toks = tail_ids.Select(t => (tokenizer.decode(t).FirstOrDefault() as string).Replace(" ", space_tok.ToString())).ToList();
            }
            else
            {
                tail_toks = tail_ids.Select(t => tokenizer.decode(t).FirstOrDefault() as string).ToList();
            }

            int batch_idx = 0;

            foreach (var (tail_id, tail_tok) in tail_ids.Zip(tail_toks))
            {
                var batch_ids = input_ids[batch_idx];

                if (torch.all(batch_ids == pad_token_id).item<bool>())
                {
                    continue;  // skip empty sequences (all pad ids)
                }

                // apply bias for alternatives (extensions) to the tail token
                // seq_bias key has to be tuple with int so have to use
                // tokenizer function to convert str to int
                var seq_bias = vocab_trie.extensions(prefix: tail_tok).ToDictionary(alt_tok => tokenizer.convert_tokens_to_ids([alt_tok]).FirstOrDefault(), alt_tok => 10.0f);

                if (seq_bias.Count == 1)
                {
                    continue; // skip if there are no token alternatives to heal with
                }

                // slightly favor original token to limit aggressive healing e.g. 'http' -> 'https'
                seq_bias[tail_id] += 1.0f;

                generation_config.update(kwargs: new Dictionary<string, dynamic>() { { "sequence_bias", seq_bias } });

                var trimmed_ids = batch_ids[..^1];

                // the latter code assumes trimmed_ids is not empty
                // so have to check the its element count
                if (trimmed_ids.numel() == 0)
                {
                    continue;
                }

                // if the prompt is a single (non-pad) token, regenerate from bos
                if ((batch_ids[batch_ids != pad_token_id]).shape[0] == 1)
                {
                    trimmed_ids[-1] = bos_token_id;
                }

                input_ids[batch_idx] = this.generate(new GenerativePreTrainedModel(), trimmed_ids.unsqueeze(0), generation_config: generation_config); ////to do

                batch_idx++;
            }

            return input_ids;
        }

        /// <summary>
        /// Expands tensors from [batch_size, ...] to [batch_size * expand_size, ...]
        /// </summary>
        /// <param name="expand_size"></param>
        /// <param name="is_encoder_decoder"></param>
        /// <param name="input_ids"></param>
        /// <param name="model_kwargs"></param>
        /// <returns></returns>
        private (torch.Tensor, Dictionary<string, dynamic>) _expand_inputs_for_generation(long expand_size = 1, bool is_encoder_decoder = false,
                                                                                          torch.Tensor input_ids = null, Dictionary<string, dynamic> model_kwargs = null)
        {
            // Do not call torch.repeat_interleave if expand_size is 1 because it clones
            // the input tensor and thus requires more memory although no change is applied
            if (expand_size == 1)
            {
                return (input_ids, model_kwargs);
            }

            Func<dynamic, dynamic> _expand_dict_for_generation = (dict_to_expand) =>
            {
                foreach (var key in dict_to_expand.Keys)
                {
                    if (dict_to_expand[key] is not null && dict_to_expand[key] is torch.Tensor tensor)
                    {
                        dict_to_expand[key] = tensor.repeat_interleave(expand_size, dim: 0);
                    }
                }

                return dict_to_expand;
            };

            if (input_ids is not null)
            {
                input_ids = input_ids.repeat_interleave(expand_size, dim: 0);
            }

            model_kwargs = _expand_dict_for_generation(model_kwargs);

            if (is_encoder_decoder)
            {
                if (model_kwargs.get<dynamic>("encoder_outputs") is null)
                {
                    throw new ValueError("If `is_encoder_decoder` is True, make sure that `encoder_outputs` is defined.");
                }

                model_kwargs["encoder_outputs"] = _expand_dict_for_generation(model_kwargs["encoder_outputs"] as BaseModelOutput);
            }

            return (input_ids, model_kwargs);
        }

        /// <summary>
        /// Prepares `decoder_input_ids` for generation with encoder-decoder models
        /// </summary>
        /// <param name="gmodel"></param>
        /// <param name="batch_size"></param>
        /// <param name="model_input_name"></param>
        /// <param name="decoder_start_token_id"></param>
        /// <param name="device"></param>
        /// <param name="model_kwargs"></param>
        /// <returns></returns>
        private (torch.Tensor, Dictionary<string, dynamic>) _prepare_decoder_input_ids_for_generation(GenerativePreTrainedModel gmodel, long batch_size,
            string model_input_name, torch.Tensor decoder_start_token_id, Device device = null, Dictionary<string, dynamic> model_kwargs = null)
        {
            torch.Tensor decoder_input_ids = null;

            // 1. Check whether the user has defined `decoder_input_ids` manually. To facilitate in terms of input naming,
            // we also allow the user to pass it under `input_ids`, if the encoder does not use it as the main input.
            if (model_kwargs is not null && model_kwargs.ContainsKey("decoder_input_ids"))
            {
                decoder_input_ids = model_kwargs.pop("decoder_input_ids");
            }
            else if (model_kwargs.ContainsKey("input_ids") && model_input_name != "input_ids")
            {
                decoder_input_ids = model_kwargs.pop("input_ids");
            }
            else
            {
                decoder_input_ids = null;
            }

            // 2. `decoder_start_token_id` must have shape (batch_size, 1)
            if (device is null)
            {
                device = gmodel.device;
            }

            if (decoder_start_token_id.ndim == 1)
            {
                if (decoder_start_token_id.shape[0] != batch_size)
                {
                    throw new ValueError($"`decoder_start_token_id` expected to have length {batch_size} but got {decoder_start_token_id.shape[0]}");
                }

                decoder_start_token_id = decoder_start_token_id.view(-1, 1);
            }
            else
            {
                decoder_start_token_id = torch.ones([batch_size, 1], dtype: torch.@long, device: device) * decoder_start_token_id;
            }

            // 3. Encoder-decoder models expect the `decoder_input_ids` to start with a special token. Let's ensure that.
            // no user input -> use decoder_start_token_id as decoder_input_ids
            if (decoder_input_ids is null)
            {
                decoder_input_ids = decoder_start_token_id;
            }
            // exception: Donut checkpoints have task-specific decoder starts and don't expect a BOS token. Note that the
            // original checkpoints can't be detected through `this.__class__.__name__.lower()`, needing custom logic.
            // See: https://github.com/huggingface/transformers/pull/31470
            else if (this.GetName().ToLower().Contains("donut") ||
                (gmodel.config.model_type == "vision-encoder-decoder" && (gmodel.config.getattr<dynamic>("encoder").model_type as string).ToLower().Contains("donut")))
            {
            }
            else if (gmodel.config.model_type == "whisper")
            {
            }
            // user input but doesn't start with decoder_start_token_id -> prepend decoder_start_token_id (and adjust
            // decoder_attention_mask if provided)
            else if ((decoder_input_ids[TensorIndex.Colon, 0].equal(decoder_start_token_id[TensorIndex.Colon, 0])).all().item<bool>())
            {
                decoder_input_ids = torch.cat([decoder_start_token_id, decoder_input_ids], dim: -1);

                if (model_kwargs.ContainsKey("decoder_attention_mask"))
                {
                    torch.Tensor decoder_attention_mask = model_kwargs["decoder_attention_mask"];
                    decoder_attention_mask = torch.cat([torch.ones_like(decoder_attention_mask)[TensorIndex.Colon, ..1], decoder_attention_mask], dim: -1);

                    model_kwargs["decoder_attention_mask"] = decoder_attention_mask;
                }
            }

            return (decoder_input_ids, model_kwargs);
        }

        private Dictionary<string, dynamic> _prepare_encoder_decoder_kwargs_for_generation(GenerativePreTrainedModel gmodel, torch.Tensor inputs_tensor,
             string model_input_name, GenerationConfig generation_config, Dictionary<string, dynamic> model_kwargs)
        {
            // 1. get encoder
            var encoder = gmodel.encoder;

            // Compatibility with Accelerate big model inference: we need the encoder to outputs stuff on the same device
            // as the inputs.
            if ((encoder as object).hasattr("_hf_hook"))
            {
                encoder._hf_hook.io_same_device = true;
            }
            else
            {
                //add_hook_to_module(encoder, AlignDevicesHook(io_same_device: true)); ////to do
            }

            // 2. Prepare encoder args and encoder kwargs from model kwargs and generation config.
            string[] irrelevant_prefix = ["decoder_", "cross_attn", "use_cache", "past_key_values", "cache_params"];

            var encoder_kwargs = model_kwargs.Where(item => !irrelevant_prefix.Any(p => item.Key.StartsWith(p))).ToDictionary();

            MethodInfo methodInfo = MethodHelper.GetMethod(encoder.GetType(), "call");
            List<string> encoder_signature = MethodHelper.GetMethodParameterNames(methodInfo);
            //var encoder_accepts_wildcard = encoder_signature.Contains("kwargs") || encoder_signature.Contains("model_kwargs"); ////xxxx

            //if (!encoder_accepts_wildcard)
            //{
            //    encoder_kwargs = encoder_kwargs.Where(item => encoder_signature.Contains(item.Key)).ToDictionary();
            //}

            encoder_kwargs["output_attentions"] = generation_config.output_attentions;
            encoder_kwargs["output_hidden_states"] = generation_config.output_hidden_states;

            // 3. make sure that encoder returns `ModelOutput`
            model_input_name = model_input_name ?? gmodel.main_input_name;
            encoder_kwargs["return_dict"] = true;
            encoder_kwargs[model_input_name] = inputs_tensor;
            var parameters = methodInfo.GetParameters();
            var dict = new Dictionary<string, dynamic>();

            ModelForwardInfo info = new ModelForwardInfo()
            {
                input_features = encoder_kwargs["input_features"],
                attention_mask = encoder_kwargs["attention_mask"]
            };

            info.kwargs = new Dictionary<string, dynamic>();

            foreach (var (key, value) in encoder_kwargs)
            {
                if (key != nameof(ModelForwardInfo.input_features) && key != nameof(ModelForwardInfo.attention_mask))
                {
                    info.kwargs.Add(key, value);
                }
            }

            //generic.merge_with_config_defaults(func); ////to do

            model_kwargs["encoder_outputs"] =  MethodHelper.Invoke(methodInfo, encoder, dict) as BaseModelOutput; //output_capturing.Utils.capture_outputs(methodInfo, encoder, info); ////to do

            return model_kwargs;
        }

        /// <summary>
        /// Tries to infer position ids given attention mask and past kv cache length. All instances when
        /// `position_ids=None` should call this method.
        /// </summary>
        /// <param name="inputs_tensor"></param>
        /// <param name="model_kwargs"></param>
        private torch.Tensor _prepare_position_ids_for_generation(torch.Tensor inputs_tensor, Dictionary<string, dynamic> model_kwargs)
        {
            // `input_ids` may be present in the model kwargs, instead of being the main input (e.g. multimodal model)
            if (model_kwargs.ContainsKey("input_ids") && model_kwargs["input_ids"].shape[1] > 0)
            {
                inputs_tensor = model_kwargs["input_ids"];
            }

            var seq_length = inputs_tensor.shape[1];
            var attention_mask = model_kwargs.get<torch.Tensor>("attention_mask");

            torch.Tensor position_ids = null;

            if (attention_mask is not null)
            {
                position_ids = attention_mask.@long().cumsum(-1) - 1;

                // We need this as otherwise padding tokens appear as -1 in position
                position_ids = position_ids.masked_fill(attention_mask == 0, 0);
            }
            else
            {
                var past_length = 0l;
                var cache = model_kwargs.get<Cache>("past_key_values");

                if (cache is not null)
                {
                    past_length = cache.get_seq_length();
                }

                position_ids = torch.arange(seq_length + past_length, dtype: torch.@long, device: inputs_tensor.device);
                position_ids = position_ids.unsqueeze(0);
            }

            return position_ids;
        }

        private torch.Tensor _prepare_attention_mask_for_generation(torch.Tensor inputs_tensor, GenerationConfig generation_config, Dictionary<string, dynamic> model_kwargs)
        {
            var pad_token_id = generation_config._pad_token_tensor;
            var eos_token_id = generation_config._eos_token_tensor;

            // `input_ids` may be present in the model kwargs, instead of being the main input (e.g. multimodal model)
            if (model_kwargs.ContainsKey("input_ids") && model_kwargs["input_ids"].shape[1] > 0)
            {
                inputs_tensor = model_kwargs["input_ids"];
            }

            // No information for attention mask inference -> return default attention mask
            var default_attention_mask = torch.ones(inputs_tensor.shape.Take(2).ToArray(), dtype: torch.@long, device: inputs_tensor.device);

            if (pad_token_id is null)
            {
                return default_attention_mask;
            }

            var is_input_ids = inputs_tensor.shape.Length == 2 && (inputs_tensor.dtype is ScalarType.Int32 or ScalarType.Int64);

            if (!is_input_ids)
            {
                return default_attention_mask;
            }

            var is_pad_token_in_inputs = (pad_token_id is not null) && (torch.isin(inputs_tensor, pad_token_id).any().item<bool>());
            var is_pad_token_not_equal_to_eos_token_id = (eos_token_id is null) || (~(torch.isin(eos_token_id, pad_token_id).any())).item<bool>();
            var can_infer_attention_mask = is_pad_token_in_inputs && is_pad_token_not_equal_to_eos_token_id;
            var attention_mask_from_padding = inputs_tensor.ne(pad_token_id).@long();

            var attention_mask = attention_mask_from_padding * can_infer_attention_mask + default_attention_mask * ~(can_infer_attention_mask ? 1 : 0);

            return attention_mask;
        }

        /// <summary>
        /// Prepares the special tokens for generation, overwriting the generation config with their processed versions
        /// converted to tensor.
        /// </summary>
        /// <param name="gmodel"></param>
        /// <param name="generation_config"></param>
        /// <param name="kwargs_has_attention_mask"></param>
        /// <param name="device"></param>
        /// <param name="batch_size"></param>
        private void _prepare_special_tokens(GenerativePreTrainedModel gmodel, GenerationConfig generation_config, bool? kwargs_has_attention_mask = null,
                                             torch.Device device = null, long? batch_size = null)
        {
            // Convert special tokens to tensors
            Func<dynamic, Device, torch.Tensor> _tensor_or_none = (token, device) =>
            {
                if (token is null)
                {
                    return null;
                }

                device = device ?? gmodel.device;

                if (token is torch.Tensor tensor)
                {
                    return tensor.to(device);
                }

                return torch.tensor(token, device: device, dtype: torch.@long);
            };

            torch.Tensor bos_token_tensor = _tensor_or_none(generation_config.bos_token_id, device);
            torch.Tensor eos_token_tensor = _tensor_or_none(generation_config.eos_token_id, device);
            torch.Tensor pad_token_tensor = _tensor_or_none(generation_config.pad_token_id, device);
            torch.Tensor decoder_start_token_tensor = _tensor_or_none(generation_config.decoder_start_token_id, device);
            var is_batched_sequence = batch_size is null || batch_size > 1;

            // for BC we also try to get `decoder_start_token_id` or `bos_token_id` (#30892)
            if (gmodel.config.is_encoder_decoder)
            {
                decoder_start_token_tensor = decoder_start_token_tensor ?? bos_token_tensor;
            }

            // We can have more than one eos token. Always treat it as a 1D tensor (when it exists).
            if (eos_token_tensor is not null && eos_token_tensor.ndim == 0)
            {
                eos_token_tensor = eos_token_tensor.unsqueeze(0);
            }

            // Set pad token if unset (and there are conditions to do so)
            if (pad_token_tensor is null && eos_token_tensor is not null)
            {
                // Only emits the warnings if batch_size>1, as batch_size==1 means no padding, thus no problems
                if (kwargs_has_attention_mask is not null && kwargs_has_attention_mask != true && is_batched_sequence)
                {
                    LogHelper.LogWarnning("The attention mask and the pad token id were not set, with a batched input. As a consequence, you may " +
                                          "observe unexpected behavior. Please pass your input's `attention_mask` to obtain reliable results.");
                }

                pad_token_tensor = eos_token_tensor[0];
            }

            // Sanity checks/warnings
            if (gmodel.config.is_encoder_decoder && decoder_start_token_tensor is null)
            {
                throw new ValueError("`decoder_start_token_id` or `bos_token_id` has to be defined for encoder-decoder generation.");
            }

            if (eos_token_tensor is not null && torch.isin(eos_token_tensor, pad_token_tensor).any().item<bool>())
            {
                // Only emits the warning if batch_size>1, as batch_size==1 means no padding, thus no problems
                if (kwargs_has_attention_mask is not null && kwargs_has_attention_mask != true && is_batched_sequence)
                {
                    LogHelper.LogWarnning("The attention mask is not set with a batched input, and cannot be inferred from input because pad token " +
                                          "is same as eos token. As a consequence, you may observe unexpected behavior. Please pass your input's " +
                                          "`attention_mask` to obtain reliable results.");
                }
            }

            if (eos_token_tensor is not null && torch.is_floating_point(eos_token_tensor) || (eos_token_tensor < 0).any().item<bool>())
            {
                LogHelper.LogWarnning($"`eos_token_id` should consist of positive integers, but is {eos_token_tensor}. Your generation " +
                                      "will not stop until the maximum length is reached. Depending on other flags, it may even crash.");
            }

            // Update generation config with the updated special tokens tensors
            // NOTE: this must be written into a different attribute name than the one holding the original special tokens
            // (in their non-tensor form), in order to enable end-to-end compilation. See
            // https://pytorch.org/docs/stable/torch.compiler_cudagraph_trees.html#limitations
            generation_config._bos_token_tensor = bos_token_tensor;
            generation_config._eos_token_tensor = eos_token_tensor;
            generation_config._pad_token_tensor = pad_token_tensor;
            generation_config._decoder_start_token_tensor = decoder_start_token_tensor;
        }

        /// <summary>
        /// This function extracts the model-specific `inputs` for generation.
        /// </summary>
        /// <param name="gmodel"></param>
        /// <param name="inputs"></param>
        /// <param name="bos_token_id"></param>
        /// <param name="model_kwargs"></param>
        /// <returns></returns>
        private (torch.Tensor, string, Dictionary<string, dynamic>) _prepare_model_inputs(GenerativePreTrainedModel gmodel, torch.Tensor inputs,
                                                                                              torch.Tensor bos_token_id, Dictionary<string, dynamic> model_kwargs)
        {
            string input_name = null;

            // 1. retrieve all kwargs that are non-None or non-model input related.
            // some encoder-decoder models have different names for model and encoder
            if (gmodel.config.is_encoder_decoder
                && gmodel.hasattr("encoder")
                && gmodel.encoder.main_input_name != gmodel.main_input_name)
            {
                input_name = gmodel.encoder.main_input_name;
            }
            else
            {
                input_name = gmodel.main_input_name;
            }

            // 2. check whether model_input_name is passed as kwarg
            // if yes and `inputs` is None use kwarg inputs
            var inputs_kwarg = model_kwargs.pop(input_name, null);

            if (inputs_kwarg is not null && inputs is not null && !inputs_kwarg.Equals(inputs))
            {
                throw new ValueError($"`inputs`: {inputs}` were passed alongside {input_name} which is not allowed. " +
                    $"Make sure to either pass {inputs} or {input_name}=...");
            }
            else if (inputs_kwarg is not null)
            {
                inputs = inputs_kwarg;
            }

            // 3. In the presence of `inputs_embeds` for text models:
            // - decoder-only models should complain if the user attempts to pass `inputs_embeds`, but the model
            // doesn't have its forwarding implemented. `inputs_embeds` is kept in `model_kwargs` and can coexist with
            // input_ids (`inputs_embeds` will be used in the 1st generation step, as opposed to `input_ids`)
            // - encoder-decoder models should complain if the user attempts to pass `inputs_embeds` and `input_ids`, and
            // pull the former to inputs. It will be used in place of `input_ids` to get the encoder hidden states.
            if (input_name == "input_ids" && model_kwargs.ContainsKey("inputs_embeds"))
            {
                if (model_kwargs["inputs_embeds"] is null)
                {
                    model_kwargs.pop("inputs_embeds");
                }
                else if (!gmodel.config.is_encoder_decoder)
                {
                    var has_inputs_embeds_forwarding = MethodHelper.GetMethodParameterNames(this.GetType(), "prepare_inputs_for_generation").Contains("inputs_embeds");

                    if (!has_inputs_embeds_forwarding)
                    {
                        throw new ValueError($"You passed `inputs_embeds` to `.generate()`, but the model class {gmodel.GetName()} " +
                                            "doesn't have its forwarding implemented. See the GPT2 implementation for an example " +
                                            "(https://github.com/huggingface/transformers/pull/21405), and feel free to open a PR with it!");
                    }

                    // In this case, `input_ids` is moved to the `model_kwargs`, so a few automations (like the creation of
                    // the attention mask) can rely on the actual model input.
                    model_kwargs["input_ids"] = this._maybe_initialize_input_ids_for_generation(gmodel, inputs, bos_token_id, model_kwargs: model_kwargs);

                    (inputs, input_name) = (model_kwargs["inputs_embeds"], "inputs_embeds");
                }
                else
                {
                    if (inputs is not null)
                    {
                        throw new ValueError("You passed `inputs_embeds` and `input_ids` to `.generate()`. Please pick one.");
                    }

                    (inputs, input_name) = (model_kwargs["inputs_embeds"], "inputs_embeds");
                }
            }

            // 4. if `inputs` is still None, try to create `input_ids` from BOS token
            inputs = this._maybe_initialize_input_ids_for_generation(gmodel, inputs, bos_token_id, model_kwargs);

            return (inputs, input_name, model_kwargs);
        }

        /// <summary>
        /// Initializes input ids for generation, if necessary.
        /// </summary>
        /// <param name="gmodel"></param>
        /// <param name="inputs"></param>
        /// <param name="bos_token_id"></param>
        /// <param name="model_kwargs"></param>
        /// <returns></returns>
        private torch.Tensor _maybe_initialize_input_ids_for_generation(GenerativePreTrainedModel gmodel, torch.Tensor inputs, torch.Tensor bos_token_id,
                                                                        Dictionary<string, dynamic> model_kwargs)
        {
            if (inputs is not null)
            {
                return inputs;
            }

            var encoder_outputs = model_kwargs.GetValueOrDefault("encoder_outputs");
            var last_hidden_state = encoder_outputs.getattr<torch.Tensor>("last_hidden_state", null);

            if (gmodel.config.is_encoder_decoder && last_hidden_state is not null)
            {
                // make dummy input_ids with value -100, as a sanity check ensuring that they won't be used for encoding
                var shape = last_hidden_state.size().SkipLast(1).ToArray();

                return torch.ones(shape, dtype: torch.@long, device: gmodel.device) * -100;
            }

            // If there is some tensor in `model_kwargs`, we can infer the batch size from it. This is helpful with
            // soft-prompting or in multimodal implementations built on top of decoder-only language models.
            long batch_size = 1;

            foreach (var value in model_kwargs.Values)
            {
                if (value is torch.Tensor)
                {
                    batch_size = value.shape[0];
                    break;
                }
            }

            if (model_kwargs.ContainsKey("inputs_embeds"))
            {
                return torch.ones(
                new long[] { batch_size, 0 },
                dtype: torch.@long,
                // Use the device of the existing tensor to avoid any potential `meta` device issue, which is likely
                // linked to the offloading behavior (keeping it on meta device). See PR #44848. Previously, it used
                // `this.device`.
                device: gmodel.device.type != DeviceType.META ? gmodel.device : model_kwargs["inputs_embeds"].device
                );
            }

            if (bos_token_id is null)
            {
                throw new ValueError("`bos_token_id` has to be defined when no `input_ids` are provided.");
            }

            return torch.ones([batch_size, 1], dtype: torch.@long, device: gmodel.device) * bos_token_id;
        }

        private void _validate_generation_mode(GenerativePreTrainedModel gmodel, string generation_mode, GenerationConfig generation_config, Dictionary<string, dynamic> generation_mode_kwargs)
        {
            var supported_modes = gmodel.getattr<List<string>>("_supported_generation_modes", null);

            if (supported_modes is not null && !supported_modes.Contains(generation_mode))
            {
                throw new ValueError($"{gmodel.GetName()} only supports {supported_modes.ToFridenlyString()}, but got " +
                                     $"generation mode '{generation_mode}'.");
            }

            if (generation_mode == GenerationMode.BEAM_SEARCH && generation_mode_kwargs.ContainsKey("streamer"))
            {
                throw new ValueError("`streamer` cannot be used with beam search (yet!). Make sure that `num_beams` is set to 1.");
            }

            if (generation_mode == GenerationMode.ASSISTED_GENERATION)
            {
                if (generation_config.num_return_sequences > 1)
                {
                    throw new ValueError("num_return_sequences has to be 1 when doing assisted generate, " +
                        $"but is {generation_config.num_return_sequences}.");
                }

                if (gmodel._is_stateful)
                {
                    // In assisted generation we need the ability to confirm whether the model would pick certain tokens,
                    // which is not possible with stateful models (they can't reset to a previous subset of generated text)
                    throw new ValueError($"assisted generation is not supported with stateful models, such as {gmodel.GetName()}");
                }
            }

            var assistant_model = generation_mode_kwargs.get<PreTrainedModel>("assistant_model");

            if (assistant_model is not null && generation_config.speculation_type != "dflash")
            {
                if (gmodel.config.is_encoder_decoder && !assistant_model.config.is_encoder_decoder)
                {
                    string[] attributes_to_check = ["encoder_attention_heads", "encoder_ffn_dim", "encoder_layers"];

                    attributes_to_check = ObjectHelper.GetPropertyNames(assistant_model.config).Where(item => attributes_to_check.Contains(item)).ToArray();

                    var are_equal = attributes_to_check.All(attr => gmodel.getattr<object>(attr).Equals(assistant_model.config.getattr<object>(attr)));

                    if (!are_equal)
                    {
                        throw new ValueError("The main model and the assistant don't have compatible encoder-dependent input shapes. " +
                                             "Ensure you load the assistant with the correct encoder-decoder class, e.g. `AutoModelForSpeechSeq2Seq` for Whisper.");
                    }
                }

                string[] doc_reference = ["(see https://huggingface.co/docs/transformers/en/generation_strategies#universal-assisted-decoding)"];

                if (gmodel.config.get_text_config().vocab_size == assistant_model.config.get_text_config().vocab_size)
                {
                    if (generation_mode_kwargs.ContainsKey("assistant_tokenizer"))
                    {
                        throw new ValueError($"`assistant_tokenizer` is not required when the main and assistant models use the same tokenizer. Please omit `assistant_tokenizer` from `generate()` {doc_reference.ToFridenlyString()}.");
                    }
                }
                else
                {
                    if (!generation_mode_kwargs.ContainsKey("tokenizer") || !generation_mode_kwargs.ContainsKey("assistant_tokenizer"))
                    {
                        throw new ValueError($"The main and assistant models have different tokenizers. Please provide `tokenizer` and `assistant_tokenizer` to `generate()` {doc_reference.ToFridenlyString()}.");
                    }
                }
            }
        }

        /// <summary>
        /// Validates model kwargs for generation. Generate argument typos will also be caught here.
        /// </summary>
        /// <param name="gmodel"></param>
        /// <param name="kwargs"></param>
        private void _validate_model_kwargs(GenerativePreTrainedModel gmodel, Dictionary<string, dynamic> model_kwargs)
        {
            // Excludes arguments that are handled before calling any model function
            //if (gmodel.config.is_encoder_decoder) ////to do
            //{
            //    foreach (var key in ArrayHelper.GetArray("decoder_input_ids"))
            //    {
            //        model_kwargs.pop(key, null);
            //    }
            //}

            var unused_model_args = new List<string>();

            var model_args = MethodHelper.GetMethodParameterNames(this.GetType(), nameof(prepare_inputs_for_generation));

            // `kwargs`/`model_kwargs` is often used to handle optional forward pass inputs like `attention_mask`. If
            // `prepare_inputs_for_generation` doesn't accept them, then a stricter check can be made ;)
            if (model_args.Contains("kwargs") || model_args.Contains("model_kwargs"))
            {
                model_args.AddRange(MethodHelper.GetMethodParameterNames(gmodel.model.GetType(), "forward"));
            }

            // Encoder-Decoder models may also need Encoder arguments from `model_kwargs`
            if (gmodel.config.is_encoder_decoder)
            {
                var base_model = this.getattr<dynamic>(gmodel.base_model_prefix, null);

                // allow encoder kwargs
                var encoder = this.getattr<dynamic>("encoder", null);

                // `MusicgenForConditionalGeneration` has `text_encoder` and `audio_encoder`.
                // Also, it has `base_model_prefix = "encoder_decoder"` but there is no `this.encoder_decoder`
                // TODO: A better way to handle this.
                if (encoder is null && base_model is not null)
                {
                    encoder = base_model.getattr<dynamic>("encoder", null);
                }

                if (encoder is not null)
                {
                    var encoder_model_args = MethodHelper.GetMethodParameterNames(encoder.GetType() as Type, "forward");

                    model_args.AddRange(encoder_model_args);
                }

                // allow decoder kwargs
                var decoder = this.getattr<dynamic>("decoder", null);

                if (decoder is null && base_model is not null)
                {
                    decoder = base_model.getattr<dynamic>("decoder", null);
                }

                if (decoder is not null)
                {
                    var decoder_model_args = MethodHelper.GetMethodParameterNames(decoder.GetType() as Type, "forward");

                    model_args.AddRange(decoder_model_args.Select(x => $"decoder_{x}"));
                }
            }

            // TransformersKwargs are model-agnostic attention and generation arguments such as 'output_attentions'
            foreach (var (key, value) in model_kwargs)
            {
                if (value is not null
                && !model_args.Contains(key)
                && !ObjectHelper.GetPropertyNames(typeof(TransformersKwargs)).Contains(key)
                && key != "debug_io")
                {
                    unused_model_args.Add(key);
                }
            }

            //if (unused_model_args.HasValue()) ////to do
            //{
            //    throw new ValueError($"The following `model_kwargs` are not used by the model: {unused_model_args.ToFridenlyString()} (note: typos in the" +
            //                         " generate arguments will also show up in this list)");
            //}
        }

        /// <summary>
        /// Returns the Hub repo for a deprecated generation mode, if any.
        /// </summary>
        /// <param name="generation_mode"></param>
        /// <param name="trust_remote_code"></param>
        /// <param name="custom_generate"></param>
        /// <returns></returns>
        private string _get_deprecated_gen_repo(string generation_mode, bool? trust_remote_code, string custom_generate = null)
        {
            var repo = generation.utils.generation_utils.GENERATION_MODES_MAPPING[generation_mode];

            if (custom_generate is not null || !repo.Contains("/"))
            {
                return null;
            }

            LogHelper.LogWarnning($"{generation_mode} was moved to a `custom_generate` repo: https://hf.co/{repo}. " +
                                 $"To prevent loss of backward compatibility, add `custom_generate='{repo}'` " +
                                "to your `generate` call before v4.62.0.");

            if (trust_remote_code != true)
            {
                throw new ValueError($"{generation_mode} requires `trust_remote_code=True` in your `generate` call, " +
                                     $"since it loads https://hf.co/{repo}.");
            }

            return repo;
        }

        /// <summary>
        /// Prepares the base generation config, then applies any generation configuration options from kwargs. This
        /// function handles retrocompatibility with respect to configuration files.
        /// </summary>
        /// <param name="gmodel"></param>
        /// <param name="generation_config"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        internal virtual (GenerationConfig, Dictionary<string, dynamic>) _prepare_generation_config(GenerativePreTrainedModel gmodel, GenerationConfig generation_config, Dictionary<string, dynamic> kwargs = null)
        {
            // parameterization priority:
            // user-defined kwargs or `generation_config` > `this.generation_config` > global default values
            // TODO (joao): per-model generation config classes.
            var generation_config_provided = generation_config is not null;

            if (generation_config is null)
            {
                // Users may modify `model.config` to control generation. This is a legacy behavior and is not supported anymore
                if (gmodel.config._get_generation_parameters().Count > 0)
                {
                    throw new ValueError("You have modified the pretrained model configuration to control generation " +
                    $"We detected the following values set - {gmodel.config._get_generation_parameters().ToFridenlyString()}. " +
                    "This strategy to control generation is not supported anymore. Please use and modify `model.generation_config` " +
                    "(see https://huggingface.co/docs/transformers/generation_strategies#default-text-generation-configuration )");
                }

                generation_config = new GenerationConfig();
            }

            // `torch.export.export` usually raises an exception if it is called
            // with ``strict=True``. deepcopy can only be processed if ``strict=False``.
            generation_config = ObjectHelper.CloneObject<GenerationConfig>(generation_config);

            // First set values from the loaded `this.generation_config`, then set default values (BC)
            //
            // Only update values that are `None`, i.e. these values were not explicitly set by users to `generate()`,
            // or values that are not present in the current config, i.e. custom entries that were set via `**kwargs`.
            // Thus we use the specific kwargs `defaults_only=True` (`None` values only) and `allow_custom_entries=True`
            // (custom entries are carried over).
            var global_defaults = GenerationConfig._get_default_generation_params();

            generation_config.update(defaults_only: true, allow_custom_entries: true, kwargs: gmodel.model.generationMixin.generation_config.to_dict());
            generation_config.update(defaults_only: true, kwargs: global_defaults);

            // Finally, if there are any kwargs, update config with it -> highest priority at the end
            var model_kwargs = generation_config.update(kwargs: kwargs);

            // Related to #40039: prior to this PR, models with sliding window attention were forced to have
            // `cache_implementation="hybrid"` (the static sliding window cache). For these models, we now want to use
            // the dynamic sliding window cache by default, so we UNSET `cache_implementation` if it is a default value.
            // (if we're inside this branch, then it is because we're using default values from the Hub)
            if (generation_config.cache_implementation == "hybrid")
            {
                generation_config.cache_implementation = null;
            }

            var leftoverKeys = kwargs.Keys.Except(model_kwargs.Keys).ToHashSet();

            // It doesn't make sense to allow kwargs and `generation_config`, that should be mutually exclusive
            if (generation_config_provided && leftoverKeys.HasValue())
            {
                var generation_kwargs = leftoverKeys;

                LogHelper.LogWarnning($"Passing `generation_config` together with generation-related " +
                                      $"arguments=({generation_kwargs.ToFridenlyString()}) is deprecated and will be removed in future versions. " +
                                      "Please pass either a `generation_config` object OR all generation " +
                                      "parameters explicitly, but not both.");
            }

            // Finally keep output_xxx args in `model_kwargs` so it can be passed to `forward`
            var output_attentions = generation_config.output_attentions;
            var output_hidden_states = generation_config.output_hidden_states;

            model_kwargs.update(output_attentions == true ? new Dictionary<string, dynamic>() { { "output_attentions", output_attentions } } : new Dictionary<string, dynamic>());
            model_kwargs.update(output_hidden_states == true ? new Dictionary<string, dynamic>() { { "output_hidden_states", output_hidden_states } } : new Dictionary<string, dynamic>());

            return (generation_config, model_kwargs);
        }

        /// <summary>
        /// Extracts and returns the generation mode related keyword arguments from the provided kwargs.
        /// </summary>
        /// <param name="custom_generate"></param>
        /// <param name="synced_gpus"></param>
        /// <param name="assistant_model"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        private Dictionary<string, dynamic> _extract_generation_mode_kwargs(dynamic custom_generate, bool? synced_gpus, PreTrainedModel assistant_model, BaseStreamer streamer, Dictionary<string, dynamic> kwargs)
        {
            var generation_mode_kwargs = new Dictionary<string, dynamic>()
            {
                {"tokenizer", kwargs.pop("tokenizer", null) },
                {"assistant_tokenizer", kwargs.pop("assistant_tokenizer", null) },
                {"assistant_model", assistant_model },
                {"streamer", streamer}
            };

            var world_size = distributed.Utils._get_torch_distributed_world_size();

            generation_mode_kwargs["synced_gpus"] = synced_gpus is null
                ? (deepspeed.is_deepspeed_zero3_enabled() || fsdp.is_fsdp_managed_module(null)) && world_size > 1
                : synced_gpus;

            generation_mode_kwargs = generation_mode_kwargs.Where(item => item.Value is not null).ToDictionary();

            // Custom_generate callables can have their own set of arguments
            // To extract them, we compare the signature with the standard _sample method
            if (custom_generate is Delegate)
            {
                var sampleParameterNames = MethodHelper.GetMethodParameterNames(this.GetType(), "_sample");
                var usual_mode_kwargs = sampleParameterNames;

                var custom_generate_kwargs = (custom_generate as Delegate).Method.GetParameters().Select(item => item.Name);

                var new_custom_keys = custom_generate_kwargs.Except(usual_mode_kwargs);
                generation_mode_kwargs = new_custom_keys.Where(k => kwargs.ContainsKey(k)).ToDictionary(k => k, k => kwargs.pop(k));
            }

            return generation_mode_kwargs;
        }

        /// <summary>
        /// Generates sequences of token ids for models with a language modeling head using **multinomial sampling** and
        /// can be used for text-decoder, text-to-text, speech-to-text, and vision-to-text models.
        /// </summary>
        /// <param name="this"></param>
        /// <param name="input_ids"></param>
        /// <param name="logits_processor"></param>
        /// <param name="stopping_criteria"></param>
        /// <param name="generation_config"></param>
        /// <param name="synced_gpus"></param>
        /// <param name="streamer"></param>
        /// <param name="model_kwargs"></param>
        /// <returns></returns>
        private dynamic _sample(GenerativePreTrainedModel gmodel,
                                torch.Tensor input_ids,
                                LogitsProcessorList logits_processor,
                                StoppingCriteriaList stopping_criteria,
                                GenerationConfig generation_config,
                                bool synced_gpus = false,
                                BaseStreamer streamer = null,
                                ModelOutput model_kwargs = null)
        {
            // init values
            var pad_token_id = generation_config._pad_token_tensor;
            var output_attentions = generation_config.output_attentions;
            var output_hidden_states = generation_config.output_hidden_states;
            var output_scores = generation_config.output_scores;
            var output_logits = generation_config.output_logits;
            var return_dict_in_generate = generation_config.return_dict_in_generate;
            var has_eos_stopping_criteria = stopping_criteria.Any(criteria => criteria.hasattr("eos_token_id"));
            var do_sample = generation_config.do_sample;
            List<torch.Tensor> encoder_attentions = null;
            List<torch.Tensor> encoder_hidden_states = null;

            // init attention / hidden states / scores tuples
            List<torch.Tensor> scores = (return_dict_in_generate == true && output_scores == true) ? [] : null;
            List<torch.Tensor> raw_logits = (return_dict_in_generate == true && output_logits == true) ? [] : null;
            List<torch.Tensor> decoder_attentions = (return_dict_in_generate == true && output_attentions == true) ? [] : null;
            List<torch.Tensor> cross_attentions = (return_dict_in_generate == true && output_attentions == true) ? [] : null;
            List<torch.Tensor> decoder_hidden_states = (return_dict_in_generate == true && output_hidden_states == true) ? [] : null;

            // if model is an encoder-decoder, retrieve encoder attention weights and hidden states
            if (return_dict_in_generate == true && gmodel.config.is_encoder_decoder)
            {
                encoder_attentions = output_attentions == true ? model_kwargs["encoder_outputs"].get("attentions") : null;
                encoder_hidden_states = output_hidden_states == true ? model_kwargs["encoder_outputs"].get("hidden_states") : null;
            }

            // keep track of which sequences are already finished
            var batch_size = input_ids.shape[0];
            var this_peer_finished = false;
            var unfinished_sequences = torch.ones(batch_size, dtype: torch.@long, device: input_ids.device);

            // `pad_token_id` is created on `inputs_tensor.device` in `_prepare_special_tokens`. For multimodal models
            // (e.g. BLIP-2, LLaVA) sharded across devices via `device_map="auto"`, `inputs_tensor` (e.g. `pixel_values`
            // on the vision encoder) and `input_ids` (on the language model) can live on different devices, so we need to
            // realign `pad_token_id` with `input_ids` to avoid cross-device ops below.
            if (pad_token_id is not null)
            {
                pad_token_id = pad_token_id.to(input_ids.device);
            }

            var callMethodInfo = MethodHelper.GetMethod(this.GetType(), "call");
            var model_forward = this._valid_auto_compile_criteria(gmodel, generation_config, model_kwargs) ?
                gmodel.model.get_compiled_call(generation_config.compile_config) :
                callMethodInfo is not null ? MethodHelper.ConvertToDelegate(callMethodInfo, this) : null;

            var prefill_consumed = false;
            var outputs = this._prefill(gmodel,
                                        input_ids,
                                        generation_config,
                                        is_first_iteration: !(generation_config.is_assistant ?? false),
                                        model_kwargs
                                    );

            // Decides whether we can defer the stopping criteria to avoid a synchronization point in between every `forward`.
            // Note that it is very important to do this only after the prefill, as we may otherwise call `activate_past_recording` on the
            // Cache, which will cause a huge unneeded memory spike if the prefill is huge and the model would otherwise drop most of the
            // states, such as if it uses sliding window or linear attention
            Cache cache = outputs[generation.utils.generation_utils.ALL_CACHE_NAMES.Where(name => outputs.ContainsKey(name)).FirstOrDefault()];

            // The cache outlives `generate` if the user asked to return it, or if it is one they passed in.
            var cache_is_returned = generation_config.return_dict_in_generate ?? false || cache.getattr("_is_user_defined", false);
            var stop_check = new StopCheck(streamer);

            while (this._has_unfinished_sequences(this_peer_finished, synced_gpus, device: input_ids.device))
            {
                if (prefill_consumed)
                {
                    long? next_sequence_length = model_kwargs["use_cache"] ? 1 : null;
                    var model_inputs = this.prepare_inputs_for_generation(gmodel, input_ids, next_sequence_length: next_sequence_length, kwargs: model_kwargs);

                    var args = model_inputs.ToDictionary(item => item.Key as dynamic, item => item.Value as dynamic);
                    args["return_dict"] = true;

                    outputs = MethodHelper.Invoke(model_forward, args) as ModelOutput;
                }

                prefill_consumed = true;

                model_kwargs = this._update_model_kwargs_for_generation(
                    outputs,
                    model_kwargs,
                    is_encoder_decoder: gmodel.config.is_encoder_decoder
                );

                if (synced_gpus && this_peer_finished)
                {
                    continue;
                }

                // Copy is needed to avoid keeping a hanging ref to outputs.logits which may be very large for first iteration
                // (the clone itself is always small)
                var next_token_logits = outputs["logits"][TensorIndex.Colon, -1].to(copy: true, dtype: torch.float32, device: input_ids.device);

                // pre-process distribution
                var next_token_scores = logits_processor.call(input_ids, next_token_logits);

                // Store scores, attentions and hidden_states when required
                if (return_dict_in_generate == true)
                {
                    if (output_scores == true)
                    {
                        scores.Add(next_token_scores);
                    }

                    if (output_logits == true)
                    {
                        raw_logits.Add(next_token_logits);
                    }

                    if (output_attentions == true)
                    {
                        decoder_attentions.AddRange(gmodel.config.is_encoder_decoder ? outputs["decoder_attentions"] : outputs["attentions"]); ////to do

                        if (gmodel.config.is_encoder_decoder)
                        {
                            cross_attentions.Add(outputs["cross_attentions"]);
                        }
                    }

                    if (output_hidden_states == true)
                    {
                        decoder_hidden_states.Add(gmodel.config.is_encoder_decoder ? outputs["decoder_hidden_states"] : outputs["hidden_states"]);
                    }
                }

                torch.Tensor next_tokens = null;

                // token selection
                if (do_sample == true)
                {
                    var probs = nn.functional.softmax(next_token_scores, dim: -1);

                    // TODO (joao): this OP throws "skipping cudagraphs due to ['incompatible ops']", find solution
                    next_tokens = torch.multinomial(probs, num_samples: 1).squeeze(1);
                }
                else
                {
                    next_tokens = torch.argmax(next_token_scores, dim: -1);
                }

                // finished sentences should have their next token be a padding token
                if (has_eos_stopping_criteria)
                {
                    next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences);
                }

                // update generated ids, model inputs, and length for next step
                input_ids = torch.cat([input_ids, next_tokens[TensorIndex.Colon, TensorIndex.None]], dim: -1);

                unfinished_sequences = unfinished_sequences & ~stopping_criteria.call(input_ids, scores);
                this_peer_finished = stop_check.call(unfinished_sequences, next_tokens, input_ids.shape[1]);

                // This is needed to properly delete outputs.logits which may be very large for first iteration
                // Otherwise a reference to outputs is kept which keeps the logits alive in the next iteration
                outputs = null;
            }

            var steps_to_undo = stop_check.finish();

            // We may need to remove the last output if we deferred the stop checks
            if (steps_to_undo > 0)
            {
                (input_ids, scores, raw_logits, decoder_attentions, cross_attentions, decoder_hidden_states) =
                   generation_utils._undo_generation_steps(
                       steps_to_undo,
                       input_ids,
                       scores,
                       raw_logits,
                       decoder_attentions,
                       cross_attentions,
                       decoder_hidden_states
                   );
            }

            if (streamer is not null)
            {
                streamer.end();
            }

            if (return_dict_in_generate == true)
            {
                cache = null;

                if (generation_utils.ALL_CACHE_NAMES.Any(cache_key => model_kwargs.ContainsKey(cache_key)))
                {
                    var cache_key = generation_utils.ALL_CACHE_NAMES.FirstOrDefault(cache_key => model_kwargs.ContainsKey(cache_key));

                    cache = model_kwargs[cache_key];
                }

                if (gmodel.config.is_encoder_decoder)
                {
                    return new GenerateEncoderDecoderOutput()
                    {
                        sequences = input_ids,
                        scores = scores,
                        logits = raw_logits,
                        encoder_attentions = encoder_attentions,
                        encoder_hidden_states = encoder_hidden_states,
                        decoder_attentions = decoder_attentions,
                        cross_attentions = cross_attentions,
                        decoder_hidden_states = decoder_hidden_states,
                        past_key_values = cache
                    };
                }
                else
                {
                    return new GenerateDecoderOnlyOutput()
                    {
                        sequences = input_ids,
                        scores = scores,
                        logits = raw_logits,
                        attentions = decoder_attentions,
                        hidden_states = decoder_hidden_states,
                        past_key_values = cache
                    };
                }

            }
            else
            {
                return input_ids;
            }
        }

        /// <summary>
        /// Update the model kwargs to account for the `num_new_tokens` new tokens that were just generated.
        /// That is, update the `attention_mask`, `position_ids`, and `token_type_ids` to account for the
        /// new tokens of the total sequence.
        /// Note that this function never slices inputs, this is performed in `prepare_inputs_for_generation`.
        /// </summary>
        /// <param name="outputs"></param>
        /// <param name="model_kwargs"></param>
        /// <param name="is_encoder_decoder"></param>
        /// <param name="num_new_tokens"></param>
        /// <returns></returns>
        private ModelOutput _update_model_kwargs_for_generation(ModelOutput outputs, ModelOutput model_kwargs,
                                                                bool is_encoder_decoder = false, int num_new_tokens = 1)
        {
            // update past_key_values keeping its naming used in model code
            foreach (var possible_cache_name in generation.utils.generation_utils.ALL_CACHE_NAMES)
            {
                if (outputs.ContainsKey(possible_cache_name))
                {
                    string cache_name = null;

                    // TODO (joao): remove output/input mismatch when these old models (xlnet, reformer) are deprecated
                    if (ArrayHelper.GetArray("past_buckets_states", "mems").Contains(possible_cache_name))
                    {
                        cache_name = "past_key_values";
                    }
                    else
                    {
                        cache_name = possible_cache_name;
                    }

                    model_kwargs[cache_name] = outputs.getattr<dynamic>(possible_cache_name);

                    break;
                }
            }

            // update token_type_ids with last value
            var token_type_ids = model_kwargs.get<dynamic>("token_type_ids");

            if (token_type_ids is not null)
            {
                model_kwargs["token_type_ids"] = torch.cat([token_type_ids, token_type_ids[TensorIndex.Colon, ^num_new_tokens..]], dim: -1);
            }

            // update mm_token_type_ids with zeros (only-text)
            var mm_token_type_ids = model_kwargs.get<dynamic>("mm_token_type_ids");

            if (mm_token_type_ids is not null)
            {
                model_kwargs["mm_token_type_ids"] = torch.cat([mm_token_type_ids, mm_token_type_ids.new_zeros((mm_token_type_ids.shape[0], num_new_tokens))], dim: -1);
            }

            // Position ids (2D or 3D sometimes)
            var position_ids_key = !is_encoder_decoder ? "position_ids" : "decoder_position_ids";
            var position_ids = model_kwargs.get<torch.Tensor>(position_ids_key);

            if (position_ids is not null)
            {
                // We want to expand to the same number of dims which is not always the same
                var required_dim = EnumerableHelper.Concat(Enumerable.Repeat(1l, (int)(position_ids.dim() - 1)), [-1l]);
                var next_position_ids = torch.arange(num_new_tokens, dtype: position_ids.dtype, device: position_ids.device).view(required_dim.ToArray())
                    + position_ids[TensorIndex.Ellipsis, ^1..]
                    + 1;

                next_position_ids = torch.cat([position_ids, next_position_ids], dim: -1);
                model_kwargs[position_ids_key] = next_position_ids;
            }

            // 2D attention mask (always 2D here)
            var attention_mask_key = !is_encoder_decoder ? "attention_mask" : "decoder_attention_mask";
            var attention_mask = model_kwargs.get<torch.Tensor>(attention_mask_key);

            if (attention_mask is not null)
            {
                model_kwargs[attention_mask_key] = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], (long)num_new_tokens)], dim: -1);
            }

            return model_kwargs;
        }

        /// <summary>
        /// Returns whether there are still unfinished sequences in the device. The existence of unfinished sequences is
        /// fed through `this_peer_finished`. ZeRO stage 3-friendly.
        /// </summary>
        /// <param name="this_peer_finished"></param>
        /// <param name="synced_gpus"></param>
        /// <param name="device"></param>
        /// <returns></returns>
        private bool _has_unfinished_sequences(torch.Tensor this_peer_finished, bool synced_gpus, Device device)
        {
            if (synced_gpus)
            {
                // Under synced_gpus the `forward` call must continue until all gpus complete their sequence.
                // The following logic allows an early break if all peers finished generating their sequence
                var this_peer_finished_flag = torch.tensor(this_peer_finished.item<bool>() ? 0.0 : 1.0, device: device);

                // send 0.0 if we finished, 1.0 otherwise
                //dist.all_reduce(this_peer_finished_flag, op = dist.ReduceOp.SUM);  // type: ignore

                // did all peers finish? the reduced sum will be 0.0 then
                if (this_peer_finished_flag.item<float>() == 0.0)
                {
                    return false;
                }
            }
            else if (this_peer_finished.item<bool>())
            {
                return false;
            }

            return true;
        }

        /// <summary>
        /// Perform the prefill stage of generation.
        /// </summary>
        /// <param name="this"></param>
        /// <param name="input_ids"></param>
        /// <param name="generation_config"></param>
        /// <param name="is_first_iteration"></param>
        /// <param name="model_kwargs"></param>
        /// <returns></returns>
        private ModelOutput _prefill(GenerativePreTrainedModel gmodel, torch.Tensor input_ids, GenerationConfig generation_config,
                                 bool is_first_iteration = true, ModelOutput model_kwargs = null)
        {
            // When restarting from previous cache, the `input_ids` are either the FULL sequence, including previous inputs,
            // or only the new tokens but in this case the attention_mask still contains the FULL sequence (because otherwise we may
            // lose some early padding tokens information). So slice inputs according to that if needed
            // When restarting from `inputs_embeds`, it's always the FULL sequence, and we always need to slice
            long? next_sequence_length = null;
            var inputs_embeds = model_kwargs.get<torch.Tensor>("inputs_embeds");
            bool use_inputs_embeds = false;

            if (!gmodel.config.is_encoder_decoder && inputs_embeds is not null && is_first_iteration)
            {
                use_inputs_embeds = true;
            }

            var cache = model_kwargs.get<Cache>("past_key_values");

            if (cache is not null)
            {
                var past_length = cache.get_seq_length();

                // It will be sliced as inputs_embeds = inputs_embeds[:, -next_sequence_length:, :] in `prepare_inputs_for_generation`
                if (use_inputs_embeds)
                {
                    next_sequence_length = model_kwargs["inputs_embeds"].shape[1] - past_length;
                }
                else
                {
                    var attention_mask_key = gmodel.model.config.is_encoder_decoder ? "decoder_attention_mask" : "attention_mask";
                    var attention_mask = model_kwargs.get<torch.Tensor>(attention_mask_key);

                    // In this case we need to slice - if it's smaller than the mask, only the new inputs were passed -> no need to do anything
                    if (attention_mask is not null && input_ids.shape[1] == attention_mask.shape[1])
                    {
                        // inputs will be sliced as `input_ids[:, -next_sequence_length :]` in `prepare_inputs_for_generation`
                        next_sequence_length = input_ids.shape[1] - past_length;
                    }
                }
            }

            // Usual prefill
            if (generation_config.prefill_chunk_size is null)
            {
                var model_inputs = this.prepare_inputs_for_generation(gmodel,
                                    input_ids,
                                    next_sequence_length: next_sequence_length,
                                    is_first_iteration: is_first_iteration,
                                    kwargs: model_kwargs
                                );

                MethodInfo methodInfo = MethodHelper.GetMethod(gmodel.model.GetType(), "forward");

                ModelForwardInfo info = new ModelForwardInfo()
                {
                    input_features = model_inputs.get<torch.Tensor>("input_features", null),
                    attention_mask = model_inputs.get<torch.Tensor>("attention_mask", null),
                    decoder_input_ids = model_inputs.get<torch.Tensor>("decoder_input_ids"),
                    decoder_attention_mask = model_inputs.get<torch.Tensor>("decoder_attention_mask"),
                    encoder_outputs = model_inputs.get<dynamic>("encoder_outputs"),
                    past_key_values = model_inputs.get<Cache>("past_key_values", null),
                    decoder_inputs_embeds = model_inputs.get<torch.Tensor>("decoder_inputs_embeds", null),
                    decoder_position_ids = model_inputs.get<torch.Tensor>("decoder_position_ids", null),
                    labels = model_inputs.get<torch.Tensor>("labels", null),
                    use_cache = model_inputs.get<bool?>("use_cache", null)
                };

                info.kwargs = new Dictionary<string, dynamic>()
                {
                    {"return_dict", true },
                    {"output_attentions", model_inputs.get<bool>("output_attentions", false) },
                    {"return_segments", model_inputs.get<bool>("return_segments", false) },
                    {"synced_gpus", model_inputs.get<bool>("synced_gpus", false)},
                    {"LocalModelDatFilePath", model_inputs.get<string>("LocalModelDatFilePath")},
                    {"feature_extractor", model_inputs.get<FeatureExtractionMixin>("feature_extractor")},
                    {"generation_config", model_inputs.get<GenerationConfig>("generation_config") },
                    {"gmodel", model_inputs.get<GenerativePreTrainedModel>("gmodel") },
                    {"encoder_outputs", model_inputs.get<BaseModelOutput>("encoder_outputs") }
                };

                var args = new Dictionary<string, dynamic>() { { "input", info } };               

                return MethodHelper.Invoke(methodInfo, gmodel.model, args);
            }
            // Chunked prefill (for very large contexts)
            else
            {
                // Even if we are not compiling the forward, flex is always compiled when used. With chunked prefill, we may
                // end up needing just a bit more graphs than the default (which is 8). Doing this avoids very cryptic warnings
                //torch.getattr<dynamic>("_dynamo").config.cache_size_limit = 64; ////to do

                var chunk_size = generation_config.prefill_chunk_size;
                var input_chunks = torch.split(input_ids, [chunk_size.Value], dim: -1);

                if (!model_kwargs.ContainsKey("past_key_values"))
                {
                    throw new ValueError("Cannot use prefill chunking without a cache");
                }

                var callMethodInfo = MethodHelper.GetMethod(this.GetType(), "call");
                var model_forward = this._valid_auto_compile_criteria(gmodel, generation_config, model_kwargs)
                    ? gmodel.model.get_compiled_call(generation_config.compile_config)
                    : callMethodInfo is not null ? MethodHelper.ConvertToDelegate(callMethodInfo, this) : null;

                var attention_mask = model_kwargs.pop<torch.Tensor>("attention_mask", null);
                var position_ids = model_kwargs.pop<torch.Tensor>("position_ids", null);
                var past_length = 0l;
                ModelOutput outputs = null;

                foreach (var input_chunk in input_chunks)
                {
                    var current_length = past_length + input_chunk.shape.LastOrDefault();

                    if (attention_mask is not null)
                    {
                        model_kwargs["attention_mask"] = attention_mask[TensorIndex.Colon, ..(int)current_length];
                    }

                    if (position_ids is not null)
                    {
                        model_kwargs["position_ids"] = position_ids[TensorIndex.Colon, (int)past_length..(int)current_length];
                    }

                    var model_inputs = this.prepare_inputs_for_generation(gmodel, input_chunk, kwargs: model_kwargs);

                    var args = new Dictionary<dynamic, dynamic>() { { "return_dict", true } };

                    foreach (var (k, v) in model_inputs)
                    {
                        args.Add(k, v);
                    }

                    outputs = MethodHelper.Invoke(model_forward, args) as ModelOutput;

                    model_kwargs["past_key_values"] = outputs["past_key_values"];
                    past_length = current_length;
                }

                // Recreate the kwargs based on the full length
                model_kwargs["attention_mask"] = attention_mask;
                model_kwargs["position_ids"] = position_ids;

                // Latest outputs contain next token logits
                return outputs;
            }
        }

        /// <summary>
        /// Determines whether to trigger auto-compilation of the model's forward pass at generation time.
        /// </summary>
        /// <param name="this"></param>
        /// <param name="generation_config"></param>
        /// <param name="model_kwargs"></param>
        /// <returns></returns>
        private bool _valid_auto_compile_criteria(GenerativePreTrainedModel gmodel, GenerationConfig generation_config, ModelOutput model_kwargs = null)
        {
            // Override: honor `disable_compile` flag
            if (generation_config.disable_compile == true)
            {
                return false;
            }

            var cache = model_kwargs.get<Cache>("past_key_values", model_kwargs.get<Cache>("cache_params"));

            // Base logic
            var valid_hardware = ArrayHelper.GetArray("cuda", "xpu", "neuron", "tpu").Contains(gmodel.device.type.ToString().ToLower())
                || (generation_config.compile_config is not null && generation_config.compile_config._compile_all_devices == true);

            // Note: for some models that only use linear attention (e.g. Mamba), even a DynamicCache is compilable since all
            // Encoder-decoder models hold that cache in a subcache, so we unwrap it to check the cache the decoder actually generates with
            var decoder_cache = cache is EncoderDecoderCache ? (cache as EncoderDecoderCache).self_attention_cache : cache;

            // Note: for some models that only use linear attention (e.g. Mamba), even a DynamicCache is compilable since all
            // layers are, but we don't want to ALWAYS compile when calling `generate`, so we check the type
            var using_compilable_cache = cache is not null && cache.is_compileable && !(decoder_cache is DynamicCache);
            var can_compile = valid_hardware && using_compilable_cache;

            // Exception 1: Some quantization methods do not support compilation
            if (gmodel.hf_quantizer is not null)
            {
                can_compile &= gmodel.hf_quantizer.is_compileable;
            }

            if (gmodel.hf_device_map.HasValue())
            {
                var all_model_devices = gmodel.hf_device_map.Values.ToHashSet();

                // Exception 2: Don't compile if the model is using CPU offload (as of April 2025, this results in a crash)
                var has_cpu_offload = all_model_devices.Contains("cpu") && all_model_devices.Count > 1;
                can_compile &= !has_cpu_offload;

                // Exception 3: Disk offload is not supported for compilation
                var has_disk_offload = all_model_devices.Contains("disk");
                can_compile &= !has_disk_offload;


            }

            // If the user has manually specified compilation options, but compilation is not possible, let's warn them
            if (generation_config.compile_config is not null && !can_compile)
            {
                LogHelper.LogWarnning("You have set `compile_config`, but we are unable to meet the criteria for compilation. Compilation " +
                    "will be skipped.");
            }

            if (can_compile)
            {
                // Finally: if we can compile, disable tokenizers parallelism
                Environment.SetEnvironmentVariable("TOKENIZERS_PARALLELISM", "0");

                // If we use FA and a static cache, we cannot compile with fullgraph
                if (generic.is_flash_attention_requested(gmodel.config))
                {
                    // only raise warning if the user passed an explicit compile-config
                    if (generation_config.compile_config is not null && generation_config.compile_config.fullgraph)
                    {
                        LogHelper.LogWarnning("When using Flash Attention and a static cache, you cannot use the option `CompileConfig(fullgraph=True)` as " +
                            "FA introduces graph breaks. We overrode the option with `fullgraph=False`.");

                        generation_config.compile_config.fullgraph = false;
                    }
                }
            }

            return can_compile;
        }

        /// <summary>
        /// Generates sequences of token ids for models with a language modeling head using **beam search decoding** and
        /// can be used for text-decoder, text-to-text, speech-to-text, and vision-to - text models.
        /// </summary>
        /// <param name="gmodel"></param>
        /// <param name="input_ids"></param>
        /// <param name="logits_processor"></param>
        /// <param name="stopping_criteria"></param>
        /// <param name="generation_config"></param>
        /// <param name="synced_gpus"></param>
        /// <param name="model_kwargs"></param>
        /// <returns></returns>
        internal dynamic _beam_search(GenerativePreTrainedModel gmodel, torch.Tensor input_ids, LogitsProcessorList logits_processor, StoppingCriteriaList stopping_criteria,
            GenerationConfig generation_config, bool synced_gpus = false, Dictionary<string, dynamic> model_kwargs = null)
        {
            // 1. init beam_search values
            var pad_token_id = generation_config._pad_token_tensor;
            var eos_token_id = generation_config._eos_token_tensor;
            var output_attentions = generation_config.output_attentions;
            var output_hidden_states = generation_config.output_hidden_states;
            var output_scores = generation_config.output_scores;
            var output_logits = generation_config.output_logits;
            var return_dict_in_generate = generation_config.return_dict_in_generate;
            var do_sample = generation_config.do_sample;
            var early_stopping = generation_config.early_stopping;
            var length_penalty = generation_config.length_penalty;
            var max_length = generation_config.max_length;
            var num_beams = generation_config.num_beams;
            var num_return_sequences = generation_config.num_return_sequences;

            var (batch_size_unflattened, cur_len) = (input_ids.shape[0], input_ids.shape[1]);
            var batch_size = (long)Math.Floor(batch_size_unflattened * 1.0 / num_beams.Value);

            // TODO (joao): standardize special cases
            string typeName = gmodel.model.GetType().Name;
            long vocab_size = 0;

            if (typeName == "MoshiDepthDecoder")
            {
                vocab_size = gmodel.model.config.getattr<long>("audio_vocab_size");
            }
            else if (typeName == "ImageGPTForCausalImageModeling")
            {
                //vocab_size = gmodel.model.get_output_embeddings().out_features; ////to do
            }
            else if (typeName == "BarkSemanticModel")
            {
                vocab_size = gmodel.model.config.getattr<long>("output_vocab_size");
            }
            else
            {
                vocab_size = gmodel.model.config.get_text_config().vocab_size ?? 0;
            }

            var decoder_prompt_len = cur_len;
            torch.Tensor this_peer_finished = false;

            // At each beam search step, we want to keep top K [K = (number of EOS tokens + 1) * `num_beams`] candidates
            // with the highest log-probabilities, or sample K continuations without replacement. We gather the top K
            // (as opposed to `num_beams`, or any number lower than K) so that we have at least `num_beams` sequences
            // non-finished to continue the live beam search, in case the top `num_beams` all select an EOS token.
            var n_eos_tokens = eos_token_id is not null ? eos_token_id.shape[0] : 0;
            long? beams_to_keep = Math.Max(2, 1 + n_eos_tokens) * num_beams;

            var top_num_beam_mask = torch.cat([torch.ones([num_beams.Value], dtype: torch.@bool), torch.zeros([beams_to_keep.Value - num_beams.Value], dtype: torch.@bool)], dim: 0)
                                    .to(input_ids.device);

            // (joao) feature lost in the refactor. Probably won't implement, hurts readability with minimal gains (there
            // are newer low-memory alternatives like the offloaded cache)
            var sequential = generation_config.low_memory;

            if (sequential == true)
            {
                throw new ValueError("`low_memory=True` is not supported after the beam search refactor. Please check the discussion in " +
                                    "#35802 *after the PR got merged*, and add a comment there if your questions are not yet answered.");
            }

            // 2. init output tuples
            List<torch.Tensor> all_scores = return_dict_in_generate == true && output_scores == true ? [] : null;
            List<torch.Tensor> raw_logits = return_dict_in_generate == true && output_logits == true ? [] : null;
            torch.Tensor beam_indices = return_dict_in_generate == true && output_logits == true ? torch.empty([]) : null;
            List<torch.Tensor> decoder_attentions = return_dict_in_generate == true && output_attentions == true ? [] : null;
            List<torch.Tensor> cross_attentions = return_dict_in_generate == true && output_attentions == true ? [] : null;
            List<torch.Tensor> decoder_hidden_states = return_dict_in_generate == true && output_hidden_states == true ? [] : null;

            torch.Tensor encoder_attentions = null;
            torch.Tensor encoder_hidden_states = null;

            // if model is an encoder-decoder, retrieve encoder attention weights and hidden states
            if (return_dict_in_generate == true && gmodel.config.is_encoder_decoder)
            {
                encoder_attentions = output_attentions == true
                    ? (model_kwargs["encoder_outputs"] as Dictionary<string, dynamic>).get<torch.Tensor>("attentions", null)
                    : null;

                encoder_hidden_states = output_hidden_states == true
                    ? (model_kwargs["encoder_outputs"] as Dictionary<string, dynamic>).get<torch.Tensor>("hidden_states", null)
                    : null;
            }

            // 3. init running tensors and static-shaped placeholders

            // per batch, beam-item holding current token in loop and completed sequences
            long output_fill_value = eos_token_id is not null ? (pad_token_id ?? eos_token_id[0] as torch.Tensor).item<long>() : -1;

            torch.Tensor running_sequences = torch.full(new long[] { batch_size, num_beams.Value, max_length.Value },
                    value: output_fill_value,
                    dtype: torch.int64,
                    device: input_ids.device
                );

            running_sequences[TensorIndex.Colon, TensorIndex.Colon, ..(int)cur_len] = this._unflatten_beam_dim(input_ids, batch_size, num_beams.Value);
            var sequences = running_sequences.detach().clone();

            // per batch, beam-item score, logprobs
            // initialise score of first beam with 0 and the rest with -1e9. This makes sure that only tokens
            // of the first beam are considered to avoid sampling the exact same tokens across all beams.
            var running_beam_scores = torch.zeros([batch_size, num_beams.Value], dtype: torch.@float, device: input_ids.device);
            running_beam_scores[TensorIndex.Colon, 1..] = -1e9;
            var beam_scores = torch.full([batch_size, num_beams.Value], value: -1e9, dtype: torch.@float, device: input_ids.device);

            // per batch, beam-item state bit indicating if sentence has finished.
            var is_sent_finished = torch.zeros([batch_size, num_beams.Value], dtype: torch.@bool, device: input_ids.device);

            // per batch state bit indicating if there is a possibility to improve the best finished sentence.
            var is_early_stop_heuristic_unsatisfied = torch.ones([batch_size, 1], dtype: torch.@bool, device: input_ids.device);

            // per batch, beam-item state bit indicating if there are valid continuations.
            var next_token_hits_stopping_criteria = torch.zeros([batch_size, num_beams.Value], dtype: torch.@bool, device: input_ids.device);

            // per batch selected beam indices
            var running_beam_indices = torch.full([batch_size, num_beams.Value, max_length.Value - cur_len], value: -1, dtype: torch.int32, device: input_ids.device);

            beam_indices = running_beam_indices.detach().clone();

            var flat_running_sequences = input_ids;
            var prefill_consumed = false;

            var model_outputs = this._prefill(gmodel, input_ids, generation_config, is_first_iteration: generation_config.is_assistant != true,
                model_kwargs: new ModelOutput(model_kwargs.ToOrdered()));

            // 4. run the generation loop
            while (this._has_unfinished_sequences(this_peer_finished, synced_gpus, device: input_ids.device))
            {
                if (prefill_consumed)
                {
                    // a. Forward current tokens, obtain the logits
                    flat_running_sequences = this._flatten_beam_dim(running_sequences[TensorIndex.Colon, TensorIndex.Colon, ..(int)cur_len]);
                    int? next_sequence_length = generic.isTrueValue(model_kwargs["use_cache"]) ? 1 : null;

                    var model_inputs = this.prepare_inputs_for_generation(gmodel, flat_running_sequences, next_sequence_length: next_sequence_length,
                                       kwargs: new ModelOutput(model_kwargs.ToOrdered()));

                    MethodInfo methodInfo = MethodHelper.GetMethod(gmodel.model.GetType(), "forward");

                    ModelForwardInfo info = new ModelForwardInfo()
                    {
                        input_features = model_inputs.get<torch.Tensor>("input_features", null),
                        attention_mask = model_inputs.get<torch.Tensor>("attention_mask", null),
                        decoder_input_ids = model_inputs.get<torch.Tensor>("decoder_input_ids"),
                        decoder_attention_mask = model_inputs.get<torch.Tensor>("decoder_attention_mask"),
                        encoder_outputs = model_inputs.get<dynamic>("encoder_outputs"),
                        past_key_values = model_inputs.get<Cache>("past_key_values", null),
                        decoder_inputs_embeds = model_inputs.get<torch.Tensor>("decoder_inputs_embeds", null),
                        decoder_position_ids = model_inputs.get<torch.Tensor>("decoder_position_ids", null),
                        labels = model_inputs.get<torch.Tensor>("labels", null),
                        use_cache = model_inputs.get<bool?>("use_cache", null)
                    };

                    info.kwargs = new Dictionary<string, dynamic>()
                    {
                        {"return_dict", true },
                        {"output_attentions", model_inputs.get<bool>("output_attentions", false) },
                        {"return_segments", model_inputs.get<bool>("return_segments", false) },
                        {"synced_gpus", model_inputs.get<bool>("synced_gpus", false)},
                        {"LocalModelDatFilePath", model_inputs.get<string>("LocalModelDatFilePath")},
                        {"feature_extractor", model_inputs.get<FeatureExtractionMixin>("feature_extractor")},
                        {"generation_config", model_inputs.get<GenerationConfig>("generation_config") },
                        {"gmodel", model_inputs.get<GenerativePreTrainedModel>("gmodel") },
                        {"encoder_outputs", model_inputs.get<BaseModelOutput>("encoder_outputs") }
                    };

                    model_outputs = MethodHelper.Invoke(methodInfo, gmodel.model, new Dictionary<string, dynamic>() { { "input", info } });
                }

                prefill_consumed = true;

                // synced_gpus: don't waste resources running the code we don't need; kwargs must be updated before skipping
                model_kwargs = this._update_model_kwargs_for_generation(model_outputs,
                    new ModelOutput(model_kwargs.ToOrdered()), is_encoder_decoder: gmodel.config.is_encoder_decoder).ToDictionary();

                if (synced_gpus && this_peer_finished.item<bool>())
                {
                    continue;
                }

                // Copy is needed to avoid keeping a hanging ref
                var logits = model_outputs.getattr<torch.Tensor>("logits")[TensorIndex.Colon, ^1, TensorIndex.Colon].to(copy: true/*, dtype: torch.float32*/, device: input_ids.device); ////to do

                // b. Compute log probs -- get log probabilities from logits, process logits with processors (*e.g.*
                // `temperature`, ...), and add new logprobs to existing running logprobs scores.
                var log_probs = nn.functional.log_softmax(logits, dim: -1);
                log_probs = logits_processor.call(flat_running_sequences, log_probs);

                // Store logits, attentions and hidden_states when required
                if (return_dict_in_generate == true)
                {
                    if (output_logits == true)
                    {
                        raw_logits = EnumerableHelper.Concat(raw_logits, [logits.clone()]);
                    }

                    if (return_dict_in_generate == true && output_scores == true)
                    {
                        all_scores = EnumerableHelper.Concat(all_scores, [log_probs.clone()]);
                    }

                    if (output_attentions == true)
                    {
                        decoder_attentions = EnumerableHelper.Concat(decoder_attentions,
                            gmodel.config.is_encoder_decoder ? model_outputs.getattr<List<torch.Tensor>>("decoder_attentions")
                            : model_outputs["attentions"] as List<torch.Tensor>); ////to do

                        if (gmodel.config.is_encoder_decoder)
                        {
                            cross_attentions = EnumerableHelper.Concat(cross_attentions, model_outputs.getattr<List<torch.Tensor>>("cross_attentions"));
                        }
                    }

                    if (output_hidden_states == true)
                    {
                        decoder_hidden_states = EnumerableHelper.Concat(decoder_hidden_states,
                            gmodel.config.is_encoder_decoder ? model_outputs.getattr<List<torch.Tensor>>("decoder_hidden_states")
                            : model_outputs.getattr<List<torch.Tensor>>("hidden_states"));
                    }
                }

                // This is needed to properly delete logits which may be very large for first iteration
                // Otherwise a reference to outputs is kept which keeps the logits alive in the next iteration
                model_outputs = null;

                log_probs = this._unflatten_beam_dim(log_probs, batch_size, num_beams.Value);
                log_probs = log_probs + running_beam_scores[TensorIndex.Colon, TensorIndex.Colon, TensorIndex.None];
                log_probs = torch.reshape(log_probs, [batch_size, num_beams.Value * vocab_size]);

                // c. Retrieve top-K continuations, i.e. select the next token (greedy or sampling) and then keep the best
                // continuations among all beams based on the accumulated scores.
                dynamic result = this._get_top_k_continuations(
                    accumulated_log_probs: log_probs,
                    running_sequences: running_sequences,
                    running_beam_indices: running_beam_indices,
                    cur_len: cur_len,
                    decoder_prompt_len: decoder_prompt_len,
                    do_sample: do_sample,
                    beams_to_keep: beams_to_keep,
                    num_beams: num_beams,
                    vocab_size: vocab_size,
                    batch_size: batch_size
                );

                var topk_log_probs = result.Item1;
                var topk_running_sequences = result.Item2;
                var topk_running_beam_indices = result.Item3;

                // d. Check which running sequences have finished
                next_token_hits_stopping_criteria = stopping_criteria.call(
                       this._flatten_beam_dim(topk_running_sequences[TensorIndex.Colon, TensorIndex.Colon, ..(int)(cur_len + 1)]),  // remove unfilled token indexes
                       all_scores
                    );

                next_token_hits_stopping_criteria = this._unflatten_beam_dim(next_token_hits_stopping_criteria, batch_size, beams_to_keep ?? 0);

                // e. Get the non-finished running `num_beams` sequences for the next generation step
                result = this._get_running_beams_for_next_iteration(
                                topk_log_probs: topk_log_probs,
                                topk_running_sequences: topk_running_sequences,
                                topk_running_beam_indices: topk_running_beam_indices,
                                next_token_hits_stopping_criteria: next_token_hits_stopping_criteria,
                                num_beams: num_beams
                            );

                running_sequences = result.Item1;
                running_beam_scores = result.Item2;
                running_beam_indices = result.Item3;

                // f. Update the completed beams if a new high score in a finished sequence is found
                result = this._update_finished_beams(
                        sequences: sequences,
                        topk_running_sequences: topk_running_sequences,
                        beam_scores: beam_scores,
                        topk_log_probs: topk_log_probs,
                        beam_indices: beam_indices,
                        topk_running_beam_indices: topk_running_beam_indices,
                        is_early_stop_heuristic_unsatisfied: is_early_stop_heuristic_unsatisfied,
                        is_sent_finished: is_sent_finished,
                        next_token_hits_stopping_criteria: next_token_hits_stopping_criteria,
                        top_num_beam_mask: top_num_beam_mask,
                        num_beams: num_beams,
                        cur_len: cur_len,
                        decoder_prompt_len: decoder_prompt_len,
                        length_penalty: length_penalty,
                        early_stopping: early_stopping
                    );

                sequences = result.Item1;
                beam_scores = result.Item2;
                beam_indices = result.Item3;
                is_sent_finished = result.Item4;

                // g. Prepare remaining data for the next iteration, including computing the stopping condition for
                // beam search as a whole (as opposed to individual beams, i.e. `stopping_criteria`)

                // pluck the cache from the beam indices that will be used in the next iteration
                // NOTE: we need to check if `self._reorder_cache` exists for special models like RAG, RecurrentGemma etc.
                if (model_kwargs.Any(cache_key => generation_utils.ALL_CACHE_NAMES.Contains(cache_key.Key)))
                {
                    var cache_key = generation_utils.ALL_CACHE_NAMES.FirstOrDefault(cache_key => model_kwargs.ContainsKey(cache_key));
                    var beam_idx = this._flatten_beam_dim(running_beam_indices[TensorIndex.Ellipsis, cur_len - decoder_prompt_len]);

                    if (gmodel.model.hasattr("_reorder_cache"))
                    {
                        //model_kwargs[cache_key] = gmodel.model._reorder_cache(model_kwargs[cache_key], beam_idx); ////to do
                    }
                    else if (MethodHelper.GetMethod(model_kwargs[cache_key].GetType(), "reorder_cache") != null)
                    {
                        (model_kwargs[cache_key] as Cache).reorder_cache(beam_idx);
                    }
                    else
                    {
                        throw new ValueError($"{gmodel.GetName()} cannot use beam search with a cache currently, as the cache cannot be reordered");
                    }
                }

                cur_len = cur_len + 1;

                is_early_stop_heuristic_unsatisfied = this._check_early_stop_heuristic(
                    is_early_stop_heuristic_unsatisfied: is_early_stop_heuristic_unsatisfied,
                    running_beam_scores: running_beam_scores,
                    beam_scores: beam_scores,
                    is_sent_finished: is_sent_finished,
                    cur_len: cur_len,
                    max_length: max_length,
                    decoder_prompt_len: decoder_prompt_len,
                    early_stopping: early_stopping,
                    length_penalty: length_penalty
                );

                this_peer_finished = ~(this._beam_search_has_unfinished_sequences(
                    is_early_stop_heuristic_unsatisfied,
                    is_sent_finished,
                    next_token_hits_stopping_criteria,
                    early_stopping
                ));
            }

            // 5. prepare outputs
            // Take best beams for each batch (the score is sorted in descending order)
            sequences = this._flatten_beam_dim(sequences[TensorIndex.Colon, ..num_return_sequences.Value, TensorIndex.Colon]);
            beam_scores = this._flatten_beam_dim(beam_scores[TensorIndex.Colon, ..num_return_sequences.Value]);
            beam_indices = this._flatten_beam_dim(beam_indices[TensorIndex.Colon, ..num_return_sequences.Value, TensorIndex.Colon]);

            // Crop the static-shaped tensors to the actual size.
            // beam_indices` is initialized with -1s, and is updated with the beam index of the generated token at each
            // step. We can use it to detect the generated length, which may be != `cur_len`  (e.g. selected beam is from a
            // previous decoding iteration)
            var max_generated_length = ((beam_indices + 1).@bool()).sum(dim: 1).max().item<long>();
            var output_length = decoder_prompt_len + max_generated_length;
            sequences = sequences[TensorIndex.Colon, ..(int)output_length];
            beam_indices = beam_indices[TensorIndex.Colon, ..(int)max_generated_length]; ;

            if (return_dict_in_generate == true)
            {
                if (output_scores != true)
                {
                    beam_scores = null;
                }

                Cache cache = null;

                if (generation_utils.ALL_CACHE_NAMES.Any(cache_key => model_kwargs.ContainsKey(cache_key)))
                {
                    var cache_key = generation_utils.ALL_CACHE_NAMES.FirstOrDefault(cache_key => model_kwargs.ContainsKey(cache_key));

                    cache = model_kwargs[cache_key];
                }

                if (gmodel.config.is_encoder_decoder)
                {
                    return new GenerateBeamEncoderDecoderOutput()
                    {
                        sequences = sequences,
                        sequences_scores = beam_scores,
                        scores = all_scores,
                        logits = raw_logits,
                        beam_indices = beam_indices,
                        encoder_attentions = encoder_attentions,
                        encoder_hidden_states = encoder_hidden_states,
                        decoder_attentions = decoder_attentions,
                        cross_attentions = cross_attentions,
                        decoder_hidden_states = decoder_hidden_states,
                        past_key_values = cache
                    };
                }
                else
                {
                    return new GenerateBeamDecoderOnlyOutput()
                    {
                        sequences = sequences,
                        sequences_scores = beam_scores,
                        scores = all_scores,
                        logits = raw_logits,
                        beam_indices = beam_indices,
                        attentions = decoder_attentions,
                        hidden_states = decoder_hidden_states,
                        past_key_values = cache
                    };
                }
            }
            else
            {
                return sequences;
            }
        }

        /// <summary>
        /// Beam Search stopping condition -- halts the generation loop if any of these conditions becomes False
        /// </summary>
        /// <param name="is_early_stop_heuristic_unsatisfied"></param>
        /// <param name="is_sent_finished"></param>
        /// <param name="next_token_hits_stopping_criteria"></param>
        /// <param name="early_stopping"></param>
        /// <returns></returns>
        private torch.Tensor _beam_search_has_unfinished_sequences(torch.Tensor is_early_stop_heuristic_unsatisfied, torch.Tensor is_sent_finished,
            torch.Tensor next_token_hits_stopping_criteria, dynamic early_stopping)
        {
            // a. Can the open beams improve the top completed scores?
            var improvement_possible = torch.any(is_early_stop_heuristic_unsatisfied);

            // b. Is there still a beam without fully completed sequences? This is only relevant if early_stopping is
            // enabled, where we want to finish as soon as all beams have a completed sequence.
            var exists_open_beam = ~(torch.all(is_sent_finished) & (early_stopping is true));

            // c. Have we hit a stopping criteria with all running sequences and have no way to continue? e.g. we have
            // reached `max_length``
            var valid_continuations = ~torch.all(next_token_hits_stopping_criteria);

            return improvement_possible & exists_open_beam & valid_continuations;
        }

        /// <summary>
        /// Determine whether early stopping is possible by checking if the best possible score of running beams
        /// could still improve upon the finished ones.
        /// </summary>
        /// <param name=""></param>
        /// <param name=""></param>
        /// <param name="running_beam_scores"></param>
        /// <param name="beam_scores"></param>
        /// <param name="is_sent_finished"></param>
        /// <param name="cur_len"></param>
        /// <param name="max_length"></param>
        /// <param name="decoder_prompt_len"></param>
        /// <param name="early_stopping"></param>
        /// <param name="length_penalty"></param>
        /// <returns></returns>
        private torch.Tensor _check_early_stop_heuristic(torch.Tensor is_early_stop_heuristic_unsatisfied,
                            torch.Tensor running_beam_scores,
                            torch.Tensor beam_scores,
                            torch.Tensor is_sent_finished,
                            long cur_len,
                            long? max_length,
                            long decoder_prompt_len,
                            dynamic early_stopping,
                            float? length_penalty)
        {
            long? best_hypothetical_length = 0;

            if (early_stopping?.ToString() == "never" && length_penalty > 0.0)
            {
                best_hypothetical_length = max_length - decoder_prompt_len;
            }
            else
            {
                best_hypothetical_length = cur_len - decoder_prompt_len;
            }

            var best_possible_running_score = running_beam_scores[TensorIndex.Colon, ..1] / (Math.Pow(best_hypothetical_length.Value, length_penalty.Value));
            var worst_finished_score = torch.where(is_sent_finished, torch.min(beam_scores, dim: 1, keepdim: true).Item1, -1.0e9);

            return is_early_stop_heuristic_unsatisfied & torch.any(best_possible_running_score > worst_finished_score, dim: -1, keepdim: true);
        }

        /// <summary>
        /// Updates the finished beams if (and only if) there are new completed sequences that have a higher score than
        /// the current finished sequences.
        /// </summary>
        /// <param name="sequences"></param>
        /// <param name="topk_running_sequences"></param>
        /// <param name="rbeam_scores"></param>
        /// <param name="topk_log_probs"></param>
        /// <param name="beam_indices"></param>
        /// <param name="topk_running_beam_indices"></param>
        /// <param name="is_early_stop_heuristic_unsatisfied"></param>
        /// <param name="is_sent_finished"></param>
        /// <param name="next_token_hits_stopping_criteria"></param>
        /// <param name="top_num_beam_mask"></param>
        /// <param name="num_beams"></param>
        /// <param name="cur_len"></param>
        /// <param name="decoder_prompt_len"></param>
        /// <param name="length_penalty"></param>
        /// <param name="early_stopping"></param>
        /// <returns></returns>
        private (torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor) _update_finished_beams(
                torch.Tensor sequences,
                torch.Tensor topk_running_sequences,
                torch.Tensor beam_scores,
                torch.Tensor topk_log_probs,
                torch.Tensor beam_indices,
                torch.Tensor topk_running_beam_indices,
                torch.Tensor is_early_stop_heuristic_unsatisfied,
                torch.Tensor is_sent_finished,
                torch.Tensor next_token_hits_stopping_criteria,
                torch.Tensor top_num_beam_mask,
                long? num_beams,
                long cur_len,
                long decoder_prompt_len,
                float? length_penalty,
                dynamic early_stopping)
        {
            // Only the top `num_beam` sequences can be considered for the final returned sequences. Remember: the
            // remaining sequences only exist as a backup to ensure that we have at least `num_beams` sequences to
            // continue.
            var did_top_num_beams_just_finished = next_token_hits_stopping_criteria & top_num_beam_mask[TensorIndex.None, TensorIndex.Colon];

            // Further process topk logits for the finished beams
            // - add length penalty
            topk_log_probs = topk_log_probs / (Math.Pow((cur_len + 1 - decoder_prompt_len), length_penalty.Value));

            // - make sure no scores can be added anymore if beam is full and early stopping is on
            var beams_in_batch_are_full = torch.all(is_sent_finished, dim: -1, keepdim: true) & (early_stopping is true); ///to do
            topk_log_probs += beams_in_batch_are_full.to(torch.float32) * -1.0e9;

            // - make sure no scores can be added anymore if improvement is not possible
            topk_log_probs += (~is_early_stop_heuristic_unsatisfied).to(torch.float32) * -1.0e9;

            // - make sure still running sequences cannot be chosen as finalized beam
            topk_log_probs += (~did_top_num_beams_just_finished) * -1.0e9;

            // Get finalized  `num_beam` sequences for the next generation step -- combine the previous finalized
            // data with the new finalized sequences (if any, non-finalized sequences have a very large negative score
            // in this step), and keep the best `num_beams` sequences.
            var merged_sequences = torch.cat([sequences, topk_running_sequences], dim: 1);
            var merged_scores = torch.cat([beam_scores, topk_log_probs], dim: 1);
            var merged_beam_indices = torch.cat([beam_indices, topk_running_beam_indices], dim: 1);
            var merged_is_sent_finished = torch.cat([is_sent_finished, did_top_num_beams_just_finished], dim: 1);
            var topk_merged_indices = torch.topk(merged_scores, k: (int)num_beams.Value).Item2;
            sequences = this._gather_beams(merged_sequences, topk_merged_indices);
            beam_scores = this._gather_beams(merged_scores, topk_merged_indices);
            beam_indices = this._gather_beams(merged_beam_indices, topk_merged_indices);
            is_sent_finished = this._gather_beams(merged_is_sent_finished, topk_merged_indices);

            return (sequences, beam_scores, beam_indices, is_sent_finished);
        }

        /// <summary>
        /// Given the top-K continuations, their scores, and whether they hit a stopping criteria, select the
        /// best non-finished beams to continue beam search in the next iteration.
        /// </summary>
        /// <param name="topk_log_probs"></param>
        /// <param name="topk_running_sequences"></param>
        /// <param name="topk_running_beam_indices"></param>
        /// <param name="next_token_hits_stopping_criteria"></param>
        /// <param name="num_beams"></param>
        /// <returns></returns>
        private (torch.Tensor, torch.Tensor, torch.Tensor) _get_running_beams_for_next_iteration(torch.Tensor topk_log_probs, torch.Tensor topk_running_sequences,
            torch.Tensor topk_running_beam_indices, torch.Tensor next_token_hits_stopping_criteria, long? num_beams)
        {
            // To prevent these just finished sequences from being used in subsequent iterations, set their log probs
            // to a very large negative value
            var topk_running_log_probs = topk_log_probs + next_token_hits_stopping_criteria.to(torch.float32) * -1.0e9;

            var next_topk_indices = torch.topk(topk_running_log_probs, k: (int)num_beams.Value).Item2;
            var running_sequences = this._gather_beams(topk_running_sequences, next_topk_indices);
            var running_beam_scores = this._gather_beams(topk_running_log_probs, next_topk_indices);
            var running_beam_indices = this._gather_beams(topk_running_beam_indices, next_topk_indices);

            return (running_sequences, running_beam_scores, running_beam_indices);
        }

        /// <summary>
        /// Get top-K continuations given the accumulated log probs on the next token.
        /// </summary>
        /// <param name="accumulated_log_probs"></param>
        /// <param name="running_sequences"></param>
        /// <param name="running_beam_indices"></param>
        /// <param name="cur_len"></param>
        /// <param name="decoder_prompt_len"></param>
        /// <param name="do_sample"></param>
        /// <param name="beams_to_keep"></param>
        /// <param name="num_beams"></param>
        /// <param name="vocab_size"></param>
        /// <param name="batch_size"></param>
        /// <returns></returns>
        private (torch.Tensor, torch.Tensor, torch.Tensor) _get_top_k_continuations(
                torch.Tensor accumulated_log_probs,
                torch.Tensor running_sequences,
                torch.Tensor running_beam_indices,
                long cur_len,
                long decoder_prompt_len,
                bool? do_sample,
                long? beams_to_keep,
                long? num_beams,
                long vocab_size,
                long batch_size)
        {
            // Gather the top K scores from _all_ beams.
            torch.Tensor topk_indices = null;
            torch.Tensor topk_log_probs = null;

            if (do_sample == true)
            {
                topk_indices = torch.multinomial(nn.functional.softmax(accumulated_log_probs, dim: -1), num_samples: beams_to_keep ?? 0);

                topk_log_probs = torch.gather(input: accumulated_log_probs, dim: 1, index: topk_indices);
            }
            else
            {
                (topk_log_probs, topk_indices) = torch.topk(accumulated_log_probs, k: (int)beams_to_keep);
            }

            // Gather K top beams, recover the beam index by floor division and token id by modulo division
            var topk_current_beam_indices = torch.floor(topk_indices / vocab_size).to_type(ScalarType.Int64);
            var topk_running_beam_indices = this._gather_beams(running_beam_indices, topk_current_beam_indices);
            var topk_running_sequences = this._gather_beams(running_sequences, topk_current_beam_indices);
            var topk_ids = topk_indices % vocab_size;

            // Update sequences for the K top-k new sequences.
            topk_running_sequences[TensorIndex.Colon, TensorIndex.Colon, cur_len] = topk_ids;

            // we want to store the beam indices with batch information -> real beam index = beam index % num beams
            var batch_offset = torch.arange(batch_size, device: topk_ids.device).view(-1, 1) * num_beams;
            var batch_modified_indices = topk_current_beam_indices + batch_offset;
            topk_running_beam_indices[TensorIndex.Colon, TensorIndex.Colon, cur_len - decoder_prompt_len] = batch_modified_indices;

            return (topk_log_probs, topk_running_sequences, topk_running_beam_indices);
        }

        /// <summary>
        /// Gathers the beam slices indexed by beam_indices into new beam array.
        /// </summary>
        /// <param name="tensor"></param>
        /// <param name="beam_indices"></param>
        /// <returns></returns>
        private torch.Tensor _gather_beams(torch.Tensor tensor, torch.Tensor beam_indices)
        {
            // `take_along_dim` requires its indices arg to have the same number of dims as `input`
            while (beam_indices.shape.Length < tensor.shape.Length)
            {
                beam_indices = beam_indices.unsqueeze(-1);
            }

            var gathered_tensor = torch.take_along_dim(input: tensor, indices: beam_indices, dim: 1);

            return gathered_tensor;
        }

        private torch.Tensor _unflatten_beam_dim(torch.Tensor tensor, long batch_size, long num_beams)
        {
            var shape = tensor.shape.ToList();

            return torch.reshape(tensor, EnumerableHelper.Concat([batch_size, num_beams], shape.Skip(1)).ToArray());
        }

        private torch.Tensor _flatten_beam_dim(torch.Tensor tensor)
        {
            var shape = tensor.shape.ToList();

            return torch.reshape(tensor, EnumerableHelper.Concat([shape[0] * shape[1]], shape.Skip(2)).ToArray());
        }
    }
}
