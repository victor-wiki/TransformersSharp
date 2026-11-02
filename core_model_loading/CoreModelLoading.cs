using NaturalSort.Extension;
using NumSharp;
using NumSharp.Utilities;
using SharpUtility.Extension;
using SharpUtility.Helper;
using System.Text.RegularExpressions;
using TorchSharp;
using TransformersSharp.distributed;
using TransformersSharp.Extension;
using TransformersSharp.integrations;
using TransformersSharp.Model;
using TransformersSharp.modeling_utils;
using TransformersSharp.quantizers;
using TransformersSharp.torch_utils;

namespace TransformersSharp.core_model_loading
{
    public class CoreModelLoading
    {
        public static readonly Type[] INTERNAL_MANY_TO_MANY_CONVERSIONS = [typeof(ErnieFuseAndSplitTextVisionExperts), typeof(ErnieSplitAndDecoupleTextVisionExperts)];

        /// <summary>
        /// Process a target pattern for reverse mapping (when targets become sources).
        /// </summary>
        /// <param name="pattern"></param>
        /// <returns></returns>
        public static (string, string) process_target_pattern(string pattern)
        {
            // Some mapping contains `^` to notify start of string when matching -> remove it during reverse mapping
            pattern = pattern.RemovePrefix("^");

            // Some mapping contains `$` to notify end of string when matching -> remove it during reverse mapping
            pattern = pattern.RemoveSuffix("$");

            // Remove negative lookahead/behind if any. This is ugly but needed for reverse mapping of
            // Qwen2.5, Sam3, Ernie4.5 VL MoE! It needs to be non greedy in case there are several
            pattern = Regex.Replace(pattern, @"\(\?.+?\)?\)", "");

            // Remove the backslash for literal dots
            pattern = pattern.Replace(@"\.", ".");

            // Allow capturing groups in patterns, i.e. to add/remove a prefix to all keys (e.g. timm_wrapper, sam3)
            var capturing_group_match = Regex.Match(pattern, @"\(.+?\)");

            string captured_group = null;

            if (capturing_group_match.Success)
            {
                captured_group = capturing_group_match.Groups[0].Value;
                pattern = pattern.Replace(captured_group, @"\1");
            }

            return (pattern, captured_group);
        }

        /// <summary>
        /// Process a source pattern for reverse mapping (when sources become targets).
        /// This is useful because usually if the original source (so now the target in reverse mode) had a `^` or `$`
        /// to restrict to start/end of string, we should do the same in reverse mode. This is why this method is conditioned
        /// on the target pattern, we want to do it only for pairs (source, target) when the original source (so the current target
        /// in reverse mode) had it.
        /// </summary>
        /// <param name="source_pattern"></param>
        /// <param name="target_pattern"></param>
        /// <returns></returns>
        public static string process_source_pattern(string source_pattern, string target_pattern)
        {
            if (target_pattern.StartsWith("^"))
            {
                source_pattern = !source_pattern.StartsWith("^") ? $"^{source_pattern}" : source_pattern;
            }

            if (target_pattern.EndsWith("$"))
            {
                source_pattern = !source_pattern.EndsWith("$") ? $"{source_pattern}$" : source_pattern;
            }

            return source_pattern;
        }

        /// <summary>
        /// We build a mapping from the keys obtained by renaming each of the checkpoint keys according to the weight_mapping rules.
        /// Then we load the tensors into the model, applying any conversion operations as needed.
        /// </summary>
        /// <param name="model"></param>
        /// <param name="state_dict"></param>
        /// <param name="load_config"></param>
        /// <param name="disk_offload_index"></param>
        public static async Task<(LoadStateDictInfo loading_info, Dictionary<string, dynamic> disk_offload_index)> convert_and_load_state_dict_in_model(
            PreTrainedModel model, Dictionary<string, torch.Tensor> state_dict, LoadStateDictConfig load_config, Dictionary<string, dynamic> disk_offload_index = null)
        {
            var base_model_prefix = model.base_model_prefix;
            var device_map = load_config.device_map ?? new Dictionary<string, dynamic>() { { "", "cpu" } };
            var hf_quantizer = load_config.hf_quantizer;
            var dtype = load_config.dtype;
            var disk_offload_folder = load_config.disk_offload_folder;
            var offload_buffers = load_config.offload_buffers;
            var dtype_plan = load_config.dtype_plan ?? new Dictionary<HashSet<string>, torch.ScalarType>();
            var weight_mapping = load_config.weight_mapping ?? new List<WeightTransform>();
            var meta_model_state_dict = model.state_dict();

            var model_buffers = model.named_buffers().Select(item => item.name).ToHashSet();

            // We start from all missing keys, and we will remove/add them from the proper containers as loading advances
            var loading_info = new LoadStateDictInfo()
            {
                missing_keys = meta_model_state_dict.Keys.ToHashSet(),
                unexpected_keys = new HashSet<string>(),
                mismatched_keys = new HashSet<(string, List<long>, List<long>)>(),
                conversion_errors = { },
                error_msgs = [],
                skipped_pp_keys = new HashSet<string>()
            };

            // We use threading by default, if not explicitly deactivated via env variable. If we have to offload,
            // we cannot use it either to control the memory as we are under memory constraints, so we need to be sequential.
            // When doing on-the-fly quantization, we also use sync loading to avoid worker threads loading full-precision
            // tensors to GPU faster than the main thread can quantize them, which would cause a large memory spike.
            var has_on_the_fly_quantization = hf_quantizer is not null && !hf_quantizer.pre_quantized;

            var renamings = weight_mapping.Where(entry => entry is WeightRenaming).Select(item => item as WeightRenaming).ToList();
            var converters = weight_mapping.Where(entry => entry is WeightConverter).Select(item => item as WeightConverter).ToList();
            var param_name_to_load = new Dictionary<string, WeightTransform>();

            string dtype_policy_alt = null;
            Dictionary<string, string> dtype_policy_by_group_name = null;

            if (dtype_plan.Count > 0)
            {
                var result = build_glob_alternation(dtype_plan.Keys.SelectMany(item => item).Select(item => item as dynamic).ToList());

                dtype_policy_alt = result.Item1;
                dtype_policy_by_group_name = result.Item2;
            }

            var pattern_to_converter = new Dictionary<string, WeightConverter>();

            foreach (var converter in converters)
            {
                foreach (var sp in converter.source_patterns)
                {
                    pattern_to_converter.Add(sp, converter);
                }
            }

            state_dict = state_dict.OrderBy(item => item.Key, StringComparison.OrdinalIgnoreCase.WithNaturalSort()).ToDictionary();

            foreach (var (original_key, tensor) in state_dict)
            {
                // 1. Rename the key according to all renaming and weight conversion patterns.
                var (renamed_key, source_pattern) = rename_source_key(original_key, renamings, converters, base_model_prefix, meta_model_state_dict);

                if (!meta_model_state_dict.ContainsKey(renamed_key) && meta_model_state_dict.ContainsKey(original_key))
                {
                    // Key should probably not have been renamed but we might need the `prefix` to be added.
                    var result = rename_source_key(original_key, [], [], base_model_prefix: base_model_prefix, meta_state_dict: meta_model_state_dict);

                    renamed_key = result.renamed_key;
                    source_pattern = result.source_pattern;
                }

                WeightTransform mapping = null;

                // 2. finally, collect the tensor into the proper converter
                if (meta_model_state_dict.ContainsKey(renamed_key))
                {
                    var empty_param = meta_model_state_dict.GetValueOrDefault(renamed_key);

                    // If we enter here, we have a WeightConverter operation to perform
                    if (source_pattern is not null)
                    {
                        var new_converter = ObjectHelper.CloneObject<WeightConverter>(pattern_to_converter[source_pattern]);

                        // each target key gets its own converter instance
                        mapping = param_name_to_load.setdefault(renamed_key, new_converter);
                    }
                    // Otherwise, only potential renaming
                    else
                    {
                        mapping = param_name_to_load.setdefault(renamed_key, new WeightRenaming(original_key, renamed_key));
                        source_pattern = original_key;
                    }

                    // 3. Handle dtype casting
                    var needs_quantization = hf_quantizer is not null && !hf_quantizer.pre_quantized && hf_quantizer.param_needs_quantization(model, renamed_key);

                    if (needs_quantization)
                    {
                        mapping.quantization_operation = hf_quantizer.get_quantize_ops();
                    }

                    var _dtype = dtype;

                    if (hf_quantizer is not null && hf_quantizer.pre_quantized
                        && (original_key != renamed_key || !(tensor.is_floating_point())))
                    {
                        // if the key was renamed as it is not available in the state dict otherwise, it means that we are deserializing it,
                        // so we need to make sure to load the tensor with the same dtype from the checkpoint
                        // TODO: make the condition more srict for native fp8 model such as qwen2moe fp8
                        _dtype = null;
                    }
                    else if (dtype_plan.Count > 0 && Regex.IsMatch(renamed_key, dtype_policy_alt))
                    {
                        var matched_dtype_pattern = Regex.Match(renamed_key, dtype_policy_alt);

                        if (matched_dtype_pattern is not null)
                        {
                            var lastGroup = matched_dtype_pattern.Groups[matched_dtype_pattern.Groups.Count - 1].Value;
                            _dtype = dtype_plan[new HashSet<string>() { dtype_policy_by_group_name[lastGroup] }];
                        }
                    }
                    else if (empty_param is not null && empty_param.dtype != _dtype)
                    {
                        _dtype = empty_param.dtype; // usually correct when initializing
                    }

                    // Per-expert sharding (EP) needs `tensor_idx` = the expert index so the
                    // distributed op selects whole experts. The signal is a `MergeModulelist`
                    // in the chain; it isn't always `operations[0]` (e.g. an FP8 quantizer
                    // prepends a scale-decode op), so scan the whole chain rather than just the head.
                    int? tensor_idx = mapping is WeightConverter && (mapping as WeightConverter).operations.Any(op => op is MergeModulelist) ?
                        (mapping.collected_tensors.GetValueOrDefault(source_pattern) ?? new List<Task<torch.Tensor>>()).Count : null;

                    // 4. Handle DTensor sharding or device_map placement 
                    var param_device = accerate.get_device(device_map, renamed_key, valid_torch_device: true);

                    dynamic sharding_op = null;

                    if (distributed.Utils.is_dtensor(empty_param))
                    {
                        sharding_op = new DtensorShardOperation(empty_param);
                    }

                    // Some parameters are so large (qwen4_exp ple_embedding is about ~95 GiB) that we cannot afford to perform the Operations
                    // directly on the device, as it will completely blow up the memory during the ops memory spike. So defer to "cpu", then
                    // accelerate will take care of putting back on correct device after loading
                    // Note that we only do it with `device_map` but not with `tp_plan`, as tp will perform local sharding before, so memory
                    // spike during conversion ops should be fine
                    if (sharding_op is null && mapping is WeightConverter && (mapping as WeightConverter).force_cpu)
                    {
                        param_device = "cpu";
                    }

                    Task<torch.Tensor> future_or_tensor = null;

                    if (original_key != "wav2vec2.encoder.pos_conv_embed.conv.weight")
                    {
                        future_or_tensor = spawn_materialize(tensor, param_device, _dtype, sharding_op: sharding_op, tensor_idx: tensor_idx);
                    }

                    mapping.add_tensor(renamed_key, original_key, source_pattern, future_or_tensor);
                }
                else if (source_pattern is not null)  // add all target keys as unexpected)
                {
                    mapping = pattern_to_converter[source_pattern];

                    foreach (var k in mapping.target_patterns)
                    {
                        _add_unmatched_checkpoint_key(renamed_key.Replace(mapping.target_patterns[0], k), model, loading_info);
                    }
                }
                else
                {
                    _add_unmatched_checkpoint_key(renamed_key, model, loading_info);
                }
            }

            try
            {
                foreach (var item in param_name_to_load)
                {
                    var first_param_name = item.Key;
                    WeightTransform mapping = item.Value;

                    try
                    {
                        var realized_value = await mapping.convert(first_param_name, model: model, config: model.config, hf_quantizer: hf_quantizer, loading_info: loading_info);

                        if (realized_value is null)
                        {
                            continue;
                        }

                        foreach (var v in realized_value)
                        {
                            var target_name = v.Key;
                            List<torch.Tensor> param = v.Value;

                            var p = param.Count > 0 ? param[0] : null;
                            var param_device = accerate.get_device(device_map, target_name);

                            // Exception for params that are so huge that they need conversions on cpu no matter what - we put them back on
                            // the correct device now (if the device_map managed to make them fit on any device, as usually they will stay on
                            // cpu and this is a no-op)
                            if (mapping.getattr<bool>("force_cpu", false) && param_device != "disk")
                            {
                                p = p.to(param_device);
                            }

                            if (param_device == "disk" && (!model_buffers.Contains(target_name) || offload_buffers))
                            {
                                disk_offload_index = offload_and_maybe_resave_param(target_name, p, loading_info, disk_offload_folder, disk_offload_index, mapping);
                            }
                            else
                            {
                                set_param_for_module(model, target_name, p, loading_info, hf_quantizer);
                            }
                        }

                        // Cleanup all the tensors that were gathered before next iteration
                        realized_value = null;
                    }
                    catch (Exception ex)
                    {
                        continue;
                    }
                }
            }
            catch (Exception ex)
            {
            }

            // Keep the current weight conversion mapping for later saving (in case it was coming directly from the user), but
            // only if it was used, i.e. it matched any weight from the checkpoints
            var model_specific_conversions = weight_mapping.Where(conversion => conversion.was_used()).ToList();
            model.weight_conversions = model_specific_conversions;

            return (loading_info, disk_offload_index);
        }

        public static void set_param_for_module(PreTrainedModel model, string target_name, torch.Tensor param_value, LoadStateDictInfo loading_info, HfQuantizer hf_quantizer)
        {
            int index = target_name.LastIndexOf(".");
            var module_path = index > 0 ? target_name.Substring(0, index) : "";
            var param_name = index > 0 ? target_name.Substring(index + 1) : target_name;

            var module_obj = !string.IsNullOrEmpty(module_path) ? model.get_submodule(module_path) : model;

            if (param_name == "_extra_state")////to do
            {
                //module_obj.set_extra_state(param_value); 
                loading_info.missing_keys.Remove(target_name);

                return;
            }

            var @ref = module_obj.getattr<torch.Tensor>(param_name);

            if (@ref is null)
            {
                loading_info.unexpected_keys.Add(target_name);
            }
            else
            {
                if (module_obj is ParametrizedConv1d && param_name == "weight")
                {
                    param_value = torch.nn.Parameter(@ref.clone(), requires_grad: @ref.is_floating_point());
                }
                else if (!(param_value is TorchSharp.Modules.Parameter) && !distributed.Utils.is_dtensor(@ref))
                {
                    if (!module_obj.buffers().Any(item => item.name == param_name))
                    {
                        param_value = torch.nn.Parameter(param_value, requires_grad: param_value.is_floating_point());
                    }
                }

                // Remove from missing keys (it's either mismatched, or all good)
                loading_info.missing_keys.Remove(target_name);

                // For DTensor parameters, compare against the local shard loaded on this rank.
                var expected_shape = /*distributed.Utils.is_dtensor(@ref) ? @ref._local_tensor().shape :*/ @ref.shape; ////to do

                if (@ref is not null && !param_value.shape.SequenceEqual(expected_shape) && hf_quantizer is null)
                {
                    loading_info.mismatched_keys.Add((target_name, param_value.shape.ToList(), expected_shape.ToList() as List<long>));
                }
                else
                {
                    if (distributed.Utils.is_dtensor(@ref))
                    {
                        var local_param = param_value is TorchSharp.Modules.Parameter ? param_value.detach() : param_value;
                        dynamic dtensor_param = null; // _dtensor_from_local_like(local_param, @ref); ////to do

                        param_value = torch.nn.Parameter(dtensor_param, requires_grad: @ref.requires_grad && dtensor_param.is_floating_point());
                    }

                    // super important otherwise _init_weight will re-init the param
                    param_value.is_hf_initialized = true;

                    module_obj.setattr(param_name, param_value);
                }
            }
        }

        /// <summary>
        /// Takes care of correctly offloading `param`. If it's not already present in the `disk_offload_index`, or if any
        /// WeightConverter operations have been applied, it will resave the new parameter. Otherwise, it will use the original
        /// `disk_offload_index` for this given param."""
        /// </summary>
        /// <param name="target_name"></param>
        /// <param name="param"></param>
        /// <param name="loading_info"></param>
        /// <param name="disk_offload_folder"></param>
        /// <param name="disk_offload_index"></param>
        /// <param name="applied_ops"></param>
        /// <returns></returns>
        public static Dictionary<string, dynamic> offload_and_maybe_resave_param(string target_name, torch.Tensor param, LoadStateDictInfo loading_info,
            string disk_offload_folder, Dictionary<string, dynamic> disk_offload_index, WeightTransform applied_ops)
        {
            // We need to remove from missing keys
            loading_info.missing_keys.Remove(target_name);

            // If not already offloaded, or if we applied any special Operation except Renaming, we need to re-save
            if (!disk_offload_index.ContainsKey(target_name) || applied_ops is WeightConverter)
            {
                disk_offload_index = accerate.offload_weight(param, target_name, disk_offload_folder, disk_offload_index);
            }

            return disk_offload_index;
        }

        /// <summary>
        /// Classify a checkpoint key that does not match the current model state dict.
        /// 
        /// During pipeline-parallel loading, each stage receives keys for the entire model even though its local state dict
        /// contains only that stage's parameters. A key owned by another stage is therefore recorded as intentionally skipped
        /// instead of unexpected.Without the key, it would be considered unexpected.
        /// </summary>
        /// <param name="key"></param>
        /// <param name="model"></param>
        /// <param name="loading_info"></param>
        private static void _add_unmatched_checkpoint_key(string key, PreTrainedModel model, LoadStateDictInfo loading_info)
        {
            var stage = model.getattr<dynamic>("_pp_stage", null);

            if (stage is null)
            {
                loading_info.unexpected_keys.Add(key);
                return;
            }

            var base_model = model.getattr<dynamic>(model.base_model_prefix);
            var owner_rank = stage.find_rank_for_key(key, base_model.layers.Count, model.base_model_prefix);
            var owned_by_another_stage = owner_rank is not null && owner_rank != stage.pp_rank;

            if (owned_by_another_stage)
            {
                loading_info.skipped_pp_keys.Add(key);
            }
            else
            {
                loading_info.unexpected_keys.Add(key);
            }
        }

        /// <summary>
        /// Materialize (and optionally shard) a tensor, asynchronously if a thread pool is provided.
        /// 
        /// When ``sharding_op`` is given the tensor is sharded according to its DTensor placements;
        /// otherwise it is simply copied to* device*/*dtype*. Without a thread pool a deferred callable
        /// is returned instead of a Future.
        /// </summary>
        /// <param name="tensor"></param>
        /// <param name="device"></param>
        /// <param name="dtype"></param>
        /// <param name="sharding_op"></param>
        /// <param name="tensor_idx"></param>
        /// <returns></returns>
        public static Task<torch.Tensor> spawn_materialize(torch.Tensor tensor, string device = null, TorchSharp.torch.ScalarType? dtype = null, DtensorShardOperation sharding_op = null, int? tensor_idx = null)
        {
            if (sharding_op is not null)
            {
                //return sharding_op.shard_tensor(tensor, tensor_idx: tensor_idx, device: device, dtype: dtype); ////to do
            }

            return new Task<torch.Tensor>(() => _materialize_copy(tensor, device, dtype));
        }

        private static torch.Tensor _materialize_copy(torch.Tensor tensor, string device = null, TorchSharp.torch.ScalarType? dtype = null)
        {
            // This slicing is what actually loads the tensor from the safetensors slice object
            tensor = tensor[torch.TensorIndex.Ellipsis];

            if (dtype is not null || device is not null)
            {
                tensor = tensor.to(device: device, type: dtype.Value);
            }

            return tensor;
        }

        /// <summary>
        /// Rename a checkpoint key by first applying all `WeightRenaming`s, then at most one `WeightConverter`.
        /// This means that the `WeightConverter` must specify the final name for the key, but some `WeightRenaming`s can act on other
        /// parts of that key beforehand.If `reverse` is True, i.e.when reverting all the `WeightTransform`s, the opposite is performed
        /// to be coherent and correctly respect the `scope_prefix` of all `WeightTransform`s: first try to match 1 `WeightConverter`, and only
        /// then try to apply all `WeightRenaming`s.Indeed, in reverse mode, all reverse transforms should be applied in the opposite order to
        /// be consistent.
        /// </summary>
        /// <param name="source_key"></param>
        /// <param name="weight_renamings"></param>
        /// <param name="weight_converters"></param>
        /// <param name="base_model_prefix"></param>
        /// <param name="meta_state_dict"></param>
        /// <param name="reverse"></param>
        /// <returns></returns>
        public static (string renamed_key, string source_pattern) rename_source_key(string source_key, List<WeightRenaming> weight_renamings, List<WeightConverter> weight_converters,
            string base_model_prefix = null, Dictionary<string, torch.Tensor> meta_state_dict = null, bool reverse = false)
        {
            var renamed_key = source_key;
            string converter_source_pattern = null;

            // 1. If `reverse` is False: apply all renamings in turns (if multiple match, it's the responsibility of the mappings to make sure
            // they are coherent).
            // Else, first apply the `WeightConverter` if any
            IEnumerable<WeightTransform> first_iterable = !reverse ? weight_renamings : weight_converters;

            foreach (var transform in first_iterable)
            {
                var result = transform.rename_source_key(renamed_key);

                renamed_key = result.renamed_key;
                var source_pattern = result.source_pattern;

                // Only break after match is we are using the `WeightConverter`s here, i.e. `reverse` is True
                if (reverse && source_pattern is not null)
                {
                    converter_source_pattern = source_pattern;
                    break;
                }
            }

            // 2. If `reverse` is False: apply renaming through weight conversions on the key if we have any WeightConverter (here we stop after
            // the first match, as we assume only 1 converter can match any source key).
            // Else, apply all the `WeightRenaming`s
            IEnumerable<WeightTransform> second_iterable = !reverse ? weight_converters : weight_renamings;

            foreach (var transform in second_iterable)
            {
                var result = transform.rename_source_key(renamed_key);

                renamed_key = result.renamed_key;
                var source_pattern = result.source_pattern;

                //Only break after match is we are using the `WeightConverter`s here, i.e. `reverse` is False
                if (!reverse && source_pattern is not null)
                {
                    converter_source_pattern = source_pattern;
                    break;
                }
            }

            // 3. check if we need to add or remove base_model_prefix if necessary (only during loading, not saving)
            if (base_model_prefix is not null && meta_state_dict is not null)
            {
                if (renamed_key.StartsWith(base_model_prefix) && meta_state_dict.GetValueOrDefault(Regex.Replace(renamed_key, $"^{base_model_prefix}.", "")) is not null)
                {
                    renamed_key = Regex.Replace(renamed_key, $"^{base_model_prefix}.", "");
                }
                else if (meta_state_dict.GetValueOrDefault($"{base_model_prefix}.{renamed_key}") is not null)
                {
                    renamed_key = $"{base_model_prefix}.{renamed_key}";
                }
            }

            return (renamed_key, converter_source_pattern);

        }

        /// <summary>
        /// Build a single alternation regex with one named group per glob.
        /// </summary>
        /// <param name="globs"></param>
        /// <returns></returns>
        public static (string, Dictionary<string, string>, Dictionary<string, string>) build_glob_alternation(List<dynamic> globs)
        {
            var src_group_to_glob = new Dictionary<string, string>();
            var tgt_group_to_glob = new Dictionary<string, string>();
            var branches = new List<string>();

            var i = 0;

            foreach (var glob in globs)
            {
                if (glob is WeightRenaming || glob is WeightConverter)
                {
                    foreach (var src in (glob as WeightTransform).source_patterns)
                    {
                        var group_name = $"g{i}";

                        src_group_to_glob[group_name] = src;
                        i += 1;

                        var body = src.Replace("*", @".*");

                        branches.Add($"(?<{group_name}>{body})");
                        tgt_group_to_glob[group_name] = glob.target_patterns[0];  // we index with the first target
                    }
                }
                else
                {
                    var group_name = $"g{i}";

                    src_group_to_glob[group_name] = glob as string;
                    i += 1;

                    var body = glob;

                    body = body.Replace("*", @".*");
                    branches.Add($"(?<{group_name}>{body})");
                    tgt_group_to_glob[group_name] = glob;
                }
            }

            var alternation = string.Join("|", branches);

            return (alternation, src_group_to_glob, tgt_group_to_glob);
        }
    }
}
