using NumSharp;
using SharpUtility.Helper;
using TorchSharp;
using TransformersSharp.cache_utils;
using TransformersSharp.configuration_utils;
using TransformersSharp.Extension;
using TransformersSharp.masking_utils;
using TransformersSharp.tokenization;
using static Tensorboard.CostGraphDef.Types;
using static Tensorboard.TensorShapeProto.Types;
using static TorchSharp.torch;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.utils
{
    public class masking_utils
    {
        private static bool _is_torch_xpu_available;

        public static readonly Dictionary<string, object> LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING = new Dictionary<string, object>()
        {
            {"full_attention", create_causal_mask},
            {"sliding_attention", create_sliding_window_causal_mask}, 
            {"chunked_attention", create_chunked_causal_mask }, 
            {"compressed_sparse_attention", create_sliding_window_causal_mask},
            {"heavily_compressed_attention", create_sliding_window_causal_mask},
            {"minimax_m3_sparse", create_causal_mask},
            // DSA always needs to materialize the mask to account for causality (no SDPA `is_cauasal` shortcut)
            {"deepseek_sparse_attention", create_causal_mask}, // allow_is_causal_skip = false
            // Force mask creation as needed in Qwen's DSA implementation
            {"qwen_sparse_attention", create_causal_mask }, // allow_is_causal_skip= false
            { "linear_attention", null /*create_recurrent_attention_mask*/}, ////to do
            {"conv", null /*create_recurrent_attention_mask*/}, ////to do
            {"hybrid", new Dictionary<string, object>() {{"full_attention", create_causal_mask}, {"linear_attention", null/*create_recurrent_attention_mask*/} } }, ////to do
            {"hybrid_sliding", new Dictionary<string, object>(){{"sliding_attention", create_causal_mask}, {"linear_attention", null/*create_recurrent_attention_mask*/ } }}  ////to do
        };


        static masking_utils()
        {
            _is_torch_xpu_available = import_utils.is_torch_xpu_available();
        }

        // Global AttentionMaskInterface shared by all models which do not need to overwrite any of the existing ones
        public static AttentionMaskInterface ALL_MASK_ATTENTION_FUNCTIONS = new AttentionMaskInterface();

        /// <summary>
        /// Create a standard bidirectional mask based on the attention implementation used (stored in the config).
        /// </summary>
        /// <param name="config"></param>
        /// <param name="inputs_embeds"></param>
        /// <param name="attention_mask"></param>
        /// <param name="encoder_hidden_states"></param>
        /// <param name="past_key_values"></param>
        /// <param name="or_mask_function"></param>
        /// <param name="and_mask_function"></param>
        /// <param name="allow_is_bidirectional_skip"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public static dynamic create_bidirectional_mask(PreTrainedConfig config,
                                                        torch.Tensor inputs_embeds,
                                                        torch.Tensor attention_mask,
                                                        torch.Tensor encoder_hidden_states = null,
                                                        dynamic past_key_values = null,
                                                        dynamic or_mask_function = null,
                                                        dynamic and_mask_function = null,
                                                        bool allow_is_bidirectional_skip = true,
                                                        Dictionary<string, dynamic> kwargs = null
            )
        {
            int? layer_idx = null;

            if (past_key_values is not null && (past_key_values as object).hasattr("is_sliding") && past_key_values.is_sliding.Contains(false))
            {
                layer_idx = past_key_values.is_sliding.index(false);
            }
            else
            {
                layer_idx = 0;
            }

            // We ignore a few irrelevant arguments at the end as we do not have a (growing) cache here
            var result = _preprocess_mask_arguments(config, inputs_embeds, attention_mask, past_key_values, null, layer_idx, encoder_hidden_states);

            var early_exit = result.Item1; //early_exit
            attention_mask = result.Item2; //attention_mask
            var q_length = result.Item4; //q_length
            var kv_length = result.Item5; //kv_length
            var q_offset = result.Item6; //q_offset
            var kv_offset = result.Item7; //kv_offset

            if (early_exit)
            {
                return attention_mask;
            }

            var embeds = encoder_hidden_states is not null ? encoder_hidden_states : inputs_embeds;
            var batch_size = embeds.shape[0];
            var dtype = embeds.dtype;

            // Use `inputs_embeds.device` to stay consistent with `_preprocess_mask_arguments`, which moves the 2D
            // `attention_mask` to that device. In model parallel setups, `encoder_hidden_states` may live on a different
            // device than `inputs_embeds` (e.g. cross-attention from a decoder to encoder states).
            var device = inputs_embeds.device;
            var mask_factory_function = bidirectional_mask_function;
            var mask_interface = ALL_MASK_ATTENTION_FUNCTIONS.get(config.attn_implementation);

            // Defaulting to using non-vmap based mask creations except when detecting
            // users passing custom mask functions (as we cannot guarantee that they
            // are properly index-based as required by our implementation).
            var use_vmap = false;

            // Allow slight deviations from the base mask
            // Note that it is very important to apply this before any other deviations of the mask (such as packed sequence mask,
            // padding mask, etc) as the resulting mask may otherwise not be correct!
            if (or_mask_function is not null)
            {
                mask_factory_function = or_masks(mask_factory_function, or_mask_function);
                allow_is_bidirectional_skip = false;
                use_vmap = true;
            }

            if (and_mask_function is not null)
            {
                mask_factory_function = and_masks(mask_factory_function, and_mask_function);
                allow_is_bidirectional_skip = false;
                use_vmap = true;
            }

            // We now create the mask
            var args = new Dictionary<dynamic, dynamic>()
                {
                    { "batch_size", batch_size},
                    { "q_length", q_length},
                    { "kv_length", kv_length},
                    { "q_offset", q_offset},
                    { "kv_offset", kv_offset},
                    { "mask_function", mask_factory_function},
                    { "attention_mask", attention_mask},
                    // Additional kwargs for sdpa
                    { "allow_is_causal_skip", false},
                    { "allow_is_bidirectional_skip", allow_is_bidirectional_skip},
                    { "dtype", dtype},  // Additional kwarg for eager 
                    { "config", config},  // Pass the config as well, in case someone wants to easily have their own mask_interface
                    { "use_vmap", use_vmap},  // Short-circuit to non-vmap expansions for the mask
                    { "device", device}
                };

            attention_mask = MethodHelper.Invoke(mask_interface, args);

            return attention_mask;
        }

        /// <summary>
        /// Returns a mask function that is the union of provided mask functions
        /// </summary>
        /// <param name="mask_functions"></param>
        /// <returns></returns>
        public static dynamic or_masks(params dynamic[] mask_functions)
        {
            Func<int, int, Tensor, int, Tensor> or_mask = (batch_idx, head_idx, q_idx, kv_idx) =>
            {
                var result = q_idx.new_zeros([], dtype: torch.@bool);

                foreach (var mask in mask_functions)
                {
                    result = result | mask(batch_idx, head_idx, q_idx, kv_idx).to(result.device);
                }

                return result;
            };

            return or_mask;
        }

        /// <summary>
        /// Returns a mask function that is the intersection of provided mask functions
        /// </summary>
        /// <param name="mask_functions"></param>
        /// <returns></returns>
        public static dynamic and_masks(params object[] mask_functions)
        {
            Func<int, int, Tensor, int, Tensor> or_mask = (batch_idx, head_idx, q_idx, kv_idx) =>
            {
                var result = q_idx.new_zeros([], dtype: torch.@bool);

                foreach (var mask in mask_functions)
                {
                    result = result & ((mask as Delegate).DynamicInvoke(new object[] { batch_idx, head_idx, q_idx, kv_idx }) as torch.Tensor)?.to(result.device);
                }

                return result;
            };

            return or_mask;
        }

        /// <summary>
        /// This creates a full bidirectional mask.
        /// </summary>
        /// <param name="batch_idx"></param>
        /// <param name="head_idx"></param>
        /// <param name="q_idx"></param>
        /// <param name="kv_idx"></param>
        /// <returns></returns>
        public static bool bidirectional_mask_function(int batch_idx, int head_idx, int q_idx, int kv_idx)
        {
            return q_idx >= 0;
        }

        /// <summary>
        /// Perform some common pre-processing of the mask arguments we get from the modeling code. Mostly determine the
        /// key-value length and offsets, and if we should early exit or not.
        /// </summary>
        /// <param name="config"></param>
        /// <param name="inputs_embeds"></param>
        /// <param name="attention_mask"></param>
        /// <param name="past_key_values"></param>
        /// <param name="position_ids"></param>
        /// <param name="layer_idx"></param>
        /// <param name="encoder_hidden_states"></param>
        /// <returns></returns>
        private static (bool early_exit, dynamic attention_mask, dynamic packed_sequence_mask, long? q_length, long? kv_length, long? q_offset, long? kv_offset)
            _preprocess_mask_arguments(PreTrainedConfig config,
                                        torch.Tensor inputs_embeds,
                                        dynamic attention_mask,
                                        dynamic past_key_values,
                                        torch.Tensor position_ids,
                                        int? layer_idx,
                                        torch.Tensor encoder_hidden_states)
        {
            // If the mask is already 4D, simply return as-is (it was already prepared, or it is custom)
            if ((attention_mask is torch.Tensor /*|| attention_mask is BlockMask*/) && attention_mask is not null && attention_mask.shape.Length == 4)  ////to do
            {
                return (true, attention_mask, null, null, null, null, null);
            }

            // For TGI/vLLM backends, or other custom attention without equivalent mask creation: we don't need a mask!
            // Note: it's not ideal to check the `_global_mapping` attribute instead of the object itself, however otherwise
            // full graph dynamo tracing (i.e. torch.export or compile with `fullgraph=True`) will fail on Python<3.11
            // with `torch._dynamo.exc.Unsupported: 'inline in skipfiles:Mapping.__contains__ | __contains__, skipped
            // according trace_rules.lookup SKIP_DIRS'` -- can be removed when we require Python>=3.11
            if (config.attn_implementation is not null && !ALL_MASK_ATTENTION_FUNCTIONS.global_mapping.ContainsKey(config.attn_implementation))
            {
                return (true, null, null, null, null, null, null);
            }

            // Move the mask to correct device, and potentially switch dtype for efficiency
            if (attention_mask is not null && attention_mask.ndim == 2)
            {
                attention_mask = attention_mask.to(device: inputs_embeds.device, dtype: torch.@bool);
            }

            var q_length = inputs_embeds.shape[1];

            dynamic q_offset = null;
            dynamic kv_length = null;
            dynamic kv_offset = null;

            // If using a cache, it can give all information about mask sizes based on seen tokens
            if (past_key_values is not null)
            {
                q_offset = past_key_values.get_query_offset(layer_idx);

                // To avoid graph breaks, StaticLayer returns a tensor instead of an int -> this has no impact on the ops, but
                // we need the correct device
                q_offset = q_offset is torch.Tensor ? q_offset.to(inputs_embeds.device) : q_offset;

                var result = past_key_values.get_mask_sizes(q_length, layer_idx);

                kv_length = result.kv_length;
                kv_offset = result.kv_offset;
            }
            // Otherwise, we infer based on our input
            else
            {
                q_offset = 0;

                // 1. Rely on input directly
                if (attention_mask is null)
                {
                    // For encoder-decoders, use encoder_hidden_states to infer kv_length if provided
                    kv_length = encoder_hidden_states is not null ? encoder_hidden_states.shape[1] : q_length;
                    kv_offset = 0;
                }
                // 2. Rely on the mask instead - needed for special cases like prefix tuning in PEFT
                //
                // This is a very unique and special case where an encoder utilizes a cache and expects its length
                // to be accounted for (usually, they should never use a cache). In general, the mask should always
                // match with the input sizes nonetheless (i.e. it does not affect others).
                // Conclusion: "prefix tuning is evil"
                else
                {
                    kv_length = attention_mask.shape[-1];
                    kv_offset = 0;
                }
            }

            // We check the position_ids for potential packed sequence format (only if the 2D attention mask is explicitly None,
            // and we don't have past_key_values, i.e. generally a training setup)
            torch.Tensor packed_sequence_mask = null;

            if (position_ids is not null && attention_mask is null && past_key_values is null)
            {
                var batch_size = inputs_embeds.shape[0];

                // The position ids are sometimes just unsqueezed, without being expanded
                if (batch_size != position_ids.shape[0])
                {
                    position_ids = position_ids.expand(batch_size, -1);
                }

                packed_sequence_mask = find_packed_sequence_indices(position_ids);
            }

            return (false, attention_mask, packed_sequence_mask, q_length, kv_length, q_offset, kv_offset);
        }

        /// <summary>
        /// Find the indices of the sequence to which each new query token in the sequence belongs when using packed
        /// tensor format (i.e. several sequences packed in the same batch dimension).
        /// </summary>
        /// <param name="position_ids"></param>
        /// <returns></returns>
        public static torch.Tensor find_packed_sequence_indices(torch.Tensor position_ids)
        {
            // What separate different sequences is when 2 consecutive positions_ids are separated by more than 1. So
            // taking the diff (by prepending the first value - 1 to keep correct indexing) and applying cumsum to the result
            // gives exactly the sequence indices
            // Note that we assume that a single sequence cannot span several batch dimensions, i.e. 1 single sequence
            // cannot be part of the end of the first batch dim and the start of the 2nd one for example
            var first_dummy_value = position_ids[TensorIndex.Colon, ..1] - 1;  // We just need the diff on this first value to be 1
            var position_diff = torch.diff(position_ids, prepend: first_dummy_value, dim: -1);
            var packed_sequence_mask = (position_diff != 1).cumsum(-1);

            // Sadly this is a dynamic control flow, so we cannot enable this check on anything compile related
            if (!import_utils.is_tracing(packed_sequence_mask) && (packed_sequence_mask[TensorIndex.Colon, -1] == 0).all().item<bool>() == true)
            {
                return null;
            }

            return packed_sequence_mask;
        }

        /// <summary>
        /// This creates a basic lower-diagonal causal mask.
        /// </summary>
        /// <param name="batch_idx"></param>
        /// <param name="head_idx"></param>
        /// <param name="q_idx"></param>
        /// <param name="kv_idx"></param>
        /// <returns></returns>
        public static bool causal_mask_function(long batch_idx, long head_idx, long q_idx, long kv_idx)
        {
            return kv_idx <= q_idx;
        }

        /// <summary>
        /// Create a 4D boolean mask of shape `(batch_size, 1, query_length, kv_length)` where a value of True indicates that
        /// the element should take part in the attention computation, and False that it should not.
        /// This function can only be used with torch>=2.5, as the context manager is otherwise not available.
        /// </summary>
        /// <param name="batch_size"></param>
        /// <param name="q_length"></param>
        /// <param name="kv_length"></param>
        /// <param name="q_offset"></param>
        /// <param name="kv_offset"></param>
        /// <param name="mask_function"></param>
        /// <param name="attention_mask"></param>
        /// <param name="local_size"></param>
        /// <param name="allow_is_causal_skip"></param>
        /// <param name="allow_is_bidirectional_skip"></param>
        /// <param name="allow_torch_fix"></param>
        /// <param name="use_vmap"></param>
        /// <param name="device"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public static torch.Tensor sdpa_mask(long batch_size, long q_length, long kv_length, long? q_offset = 0, long? kv_offset = 0,
                                    Delegate mask_function = null,
                                    Tensor attention_mask = null,
                                    int? local_size = null,
                                    bool allow_is_causal_skip = true,
                                    bool allow_is_bidirectional_skip = false,
                                    bool allow_torch_fix = true,
                                    bool use_vmap = false,
                                    Device device = null,
                                    Dictionary<string, dynamic> kwargs = null)
        {
            device ??= new Device("cpu");

            if (mask_function == null)
            {
                mask_function = causal_mask_function;
            }

            // Potentially pad the 2D mask
            var padding_mask = prepare_padding_mask(attention_mask, kv_length, kv_offset ?? 0);

            // Under specific conditions, we can avoid materializing the mask
            //   1. Causal masks can rely on the `is_causal` argument
            //   2. Bidirectional do not need any further processing (no bias)
            if (allow_is_causal_skip && _ignore_causal_mask_sdpa(padding_mask, q_length, kv_length, q_offset.Value, kv_offset.Value, local_size))
            {
                return null;
            }

            if (allow_is_bidirectional_skip && _ignore_bidirectional_mask_sdpa(padding_mask, kv_length, local_size))
            {
                return null;
            }

            // Potentially add the padding 2D mask
            if (padding_mask is not null)
            {
                mask_function = and_masks(mask_function, padding_mask_function(padding_mask));
            }

            var batch_arange = torch.arange(batch_size, device: device);
            var head_arange = torch.arange(1, device: device);
            var q_arange = torch.arange(q_length, device: device) + q_offset;
            var kv_arange = torch.arange(kv_length, device: device) + kv_offset;

            // Actual mask creation
            // Option 1: Fast non-vmap mask creation (default)
            if (!use_vmap)
            {
                // Apply mask function element-wise through broadcasting
                var result = _non_vmap_expansion_sdpa(batch_arange, head_arange, q_arange, kv_arange);
                attention_mask = (Tensor)mask_function.DynamicInvoke(result.Item1, result.Item2, result.Item3, result.Item4);

                // Expand the mask to match batch size and query length if they weren't used in the mask function
                attention_mask = attention_mask.expand(batch_size, -1, q_length, kv_length);
            }
            // Option 2: Vmap mask creation (torch>=2.6 and custom patterns)
            else
            {
                // This creates the 4D mask easily. Note that we need this context manager as vmap cannot handle slicing a tensor from
                // scalar tensor (it internally calls `.item()` which vmap does not allow, but this context works around it
                // We don't need to add an offset to the mask_function either, as we vmap directly the correct indices for k and kv indices

                attention_mask = (Tensor)_vmap_expansion_sdpa(mask_function).DynamicInvoke(batch_arange, head_arange, q_arange, kv_arange);
            }

            return attention_mask;
        }

        /// <summary>
        /// Used to vmap our mask_functions over the all 4 dimensions (b_idx, h_idx, q_idx, kv_idx) of the inputs.
        /// Using vmap here allows us to keep the performance of vectorized ops, while having a single set of primitive
        /// functions between attention interfaces(i.e.between flex and sdpa/eager, FA2 being a bit different).
        /// </summary>
        /// <param name="mask_function"></param>
        /// <returns></returns>
        private static Delegate _vmap_expansion_sdpa(Delegate mask_function)
        {
            // We vmap the function over all 4 dimensions, broadcasting [b_idx, h_idx, q_idx, kv_idx]
            var dimensions = new List<(dynamic, dynamic, dynamic, dynamic)> { (TensorIndex.None, TensorIndex.None, TensorIndex.None, 0), (TensorIndex.None, TensorIndex.None, 0, TensorIndex.None), (TensorIndex.None, 0, TensorIndex.None, TensorIndex.None), (0, TensorIndex.None, TensorIndex.None, TensorIndex.None) };

            foreach (var dims in dimensions)
            {
                ////to do
            }

            return mask_function;
        }

        /// <summary>
        /// Used to broadcast our mask_functions over the all 4 dimensions (b_idx, h_idx, q_idx, kv_idx) of the inputs.
        /// Allows the usage of any index-based mask function without relying on vmap.
        /// 
        /// NOTE: This is limited to index based functions only and is not guaranteed to work otherwise.
        /// Reference:https://github.com/huggingface/optimum-onnx/blob/c123e8f4fab61b54a8e0e31ce74462bcacca576e/optimum/exporters/onnx/model_patcher.py#L362-L365
        /// </summary>
        /// <param name="batch_indices"></param>
        /// <param name="head_indices"></param>
        /// <param name="q_indices"></param>
        /// <param name="kv_indices"></param>
        /// <returns></returns>
        private static (torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor) _non_vmap_expansion_sdpa(Tensor batch_indices, Tensor head_indices, Tensor q_indices, Tensor kv_indices)
        {
            batch_indices = batch_indices[TensorIndex.Colon, TensorIndex.None, TensorIndex.None, TensorIndex.None];
            head_indices = head_indices[TensorIndex.None, TensorIndex.Colon, TensorIndex.None, TensorIndex.None];
            q_indices = q_indices[TensorIndex.None, TensorIndex.None, TensorIndex.Colon, TensorIndex.None];
            kv_indices = kv_indices[TensorIndex.None, TensorIndex.None, TensorIndex.None, TensorIndex.Colon];

            return (batch_indices, head_indices, q_indices, kv_indices);
        }

        /// <summary>
        /// This return the mask_function function corresponding to a 2D padding mask.
        /// </summary>
        /// <param name="padding_mask"></param>
        /// <returns></returns>
        public static Delegate padding_mask_function(Tensor padding_mask)
        {
            Func<int, int, int, int, bool> inner_mask = (batch_idx, head_idx, q_idx, kv_idx) =>
            {
                // Note that here the mask should ALWAYS be at least of the max `kv_index` size in the dimension 1. This is because
                // we cannot pad it here in the mask_function as we don't know the final size, and we cannot try/except, as it is not
                // vectorizable on accelerator devices
                return padding_mask[batch_idx, kv_idx].item<bool>();
            };

            return inner_mask;
        }

        /// <summary>
        /// Detects whether the causal mask can be ignored in case PyTorch's SDPA is used, rather relying on SDPA's `is_causal` argument.
        /// 
        /// In case no token is masked in the 2D `padding_mask` argument, if `query_length == 1` or
        /// `key_value_length == query_length`, we rather rely on SDPA `is_causal` argument to use causal/non-causal masks,
        /// allowing to dispatch to the flash attention kernel (that can otherwise not be used if a custom `attn_mask` is
        /// passed).
        /// </summary>
        /// <param name="padding_mask"></param>
        /// <param name="q_length"></param>
        /// <param name="kv_length"></param>
        /// <param name="q_offset"></param>
        /// <param name="kv_offset"></param>
        /// <param name="local_attention_size"></param>
        /// <returns></returns>
        private static bool _ignore_causal_mask_sdpa(Tensor padding_mask, long q_length, long kv_length, long q_offset, long kv_offset, int? local_attention_size = null)
        {
            if (padding_mask is not null && padding_mask.shape.LastOrDefault() > kv_length)
            {
                var mask_indices = torch.arange(kv_length, device: padding_mask.device) + kv_offset;

                padding_mask = padding_mask[TensorIndex.Colon, mask_indices];
            }


            // When using `torch.export` or `torch.onnx.dynamo_export`, we must pass an example input, and `is_causal` behavior is
            // hard-coded to the forward. If a user exports a model with query_length > 1, the exported model will hard-code `is_causal=True`
            // which is in general wrong (see https://github.com/pytorch/pytorch/issues/108108). Thus, we only set
            // `ignore_causal_mask = True` if we are not tracing
            if (import_utils.is_tracing(padding_mask))
            {
                return false;
            }

            // In this case, we need to add special patterns to the mask no matter what, so we cannot use any of the later skip conditions
            if (local_attention_size is not null && kv_length >= local_attention_size)
            {
                return false;
            }

            // If `q_length == 1`, we then use `is_causal=False` in sdpa integration to mimic lower-right alignment. If `kv_length == q_length`,
            // we use `is_causal=True` as upper-left alignment (torch's default) is the same as lower-right in this case. If we have padding,
            // we need to add padding to the mask, so cannot be skipped
            if ((q_length == 1 || kv_length == q_length) && (padding_mask is null || fast_all(padding_mask).item<bool>()))
            {
                return true;
            }

            // Additional case to optimize prefill: if the cache is empty (`q_offset == 0`), we can use `is_causal=True` even
            // with a padding_mask, if the padding_mask only contains padding related to "future k/v tokens" of the static k/v states
            // returned by StaticCaches. This works thanks to the upper-left alignment of sdpa's `is_causal` mask
            if (q_offset == 0 && (padding_mask is null || (fast_all(padding_mask[TensorIndex.Colon, ..(int)q_length]).item<bool>() && fast_all(~padding_mask[TensorIndex.Colon, (int)q_length..]).item<bool>())))
            {
                return true;
            }

            return false;
        }

        /// <summary>
        /// Similar to `tensor.all()`, but uses an implementation with `tensor.sum()`, which is actually much faster.
        /// </summary>
        /// <param name="tensor"></param>
        public static torch.Tensor fast_all(Tensor tensor)
        {
            return tensor.sum() == tensor.numel();
        }

        /// <summary>
        /// Detects whether the bidirectional mask can be ignored in case PyTorch's SDPA is used.
        /// 
        /// In case no token is masked in the 2D `padding_mask` argument and no local attention constraint applies
        /// (i.e. `local_attention_size` is None or `kv_length < local_attention_size`), we skip mask creation,
        /// allowing to dispatch to the flash attention kernel (that can otherwise not be used if a custom `attn_mask` is
        /// passed).
        /// </summary>
        /// <param name="padding_mask"></param>
        /// <param name="kv_length"></param>
        /// <param name="local_attention_size"></param>
        /// <returns></returns>
        private static bool _ignore_bidirectional_mask_sdpa(Tensor padding_mask, long kv_length, int? local_attention_size = null)
        {
            if (_is_torch_xpu_available)
            {
                // XPU devices have special handling for mask skipping:
                // - Skip if no padding and no local attention constraint
                return _can_skip_bidirectional_mask_xpu(padding_mask, kv_length, local_attention_size);
            }

            // When using `torch.export` or `torch.onnx.dynamo_export`, we need to avoid to check the contents of the mask;
            // otherwise, we will encounter dynamic control flows
            if (!import_utils.is_tracing(padding_mask) && (padding_mask is null || padding_mask.all().item<bool>())
                //in this case we need to add special patterns to the mask so cannot be skipped otherwise
                && (local_attention_size is null || kv_length < local_attention_size)
                )
            {
                return true;
            }

            return false;
        }

        /// <summary>
        /// XPU-specific logic for determining if we can skip bidirectional mask creation.
        /// 
        /// For XPU devices, we have special handling:
        /// - Skip if no padding and no local attention constraint
        /// </summary>
        /// <param name="padding_mask"></param>
        /// <param name="kv_length"></param>
        /// <param name="local_attention_size"></param>
        /// <returns></returns>
        private static bool _can_skip_bidirectional_mask_xpu(Tensor padding_mask, long kv_length, int? local_attention_size = null)
        {
            if (import_utils.is_tracing(padding_mask))
            {
                return false;
            }

            // Check local attention constraint (same as CUDA)
            if (local_attention_size is not null && kv_length >= local_attention_size)
            {
                return false;
            }

            if (padding_mask is null)
            {
                // Without padding mask, can always skip for full bidirectional attention
                return true;
            }

            // Skip only if no padding tokens present
            return padding_mask.all().item<bool>();
        }

        /// <summary>
        /// From the 2D attention mask, prepare the correct padding mask to use by potentially padding it.
        /// </summary>
        /// <param name="attention_mask"></param>
        /// <param name="kv_length"></param>
        /// <param name="kv_offset"></param>
        /// <returns></returns>
        public static torch.Tensor prepare_padding_mask(torch.Tensor attention_mask, long kv_length, long kv_offset)
        {
            var local_padding_mask = attention_mask;

            if (attention_mask is not null)
            {
                // Pad it if necessary
                var padding_length = kv_length + kv_offset - attention_mask.shape.LastOrDefault();

                if (padding_length > 0)
                {
                    local_padding_mask = torch.nn.functional.pad(attention_mask, (0, padding_length));
                }
            }

            return local_padding_mask;
        }

        /// <summary>
        /// Returns a mask function that is the union of provided mask functions
        /// </summary>
        /// <param name="mask_functions"></param>
        /// <returns></returns>
        public static Delegate or_masks(List<Delegate> mask_functions)
        {
            Func<torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor> or_mask = (batch_idx, head_idx, q_idx, kv_idx) =>
            {
                var result = q_idx.new_zeros([], dtype: torch.@bool);

                foreach (var mask in mask_functions)
                {
                    result = result | (mask.DynamicInvoke(batch_idx, head_idx, q_idx, kv_idx) as torch.Tensor).to(result.device); ////to do
                }

                return result;
            };

            return or_mask;
        }

        /// <summary>
        /// This return the mask_function function corresponding to a 2D packed sequence mask.
        /// </summary>
        /// <param name="packed_sequence_mask"></param>
        /// <returns></returns>
        public static Delegate packed_sequence_mask_function(torch.Tensor packed_sequence_mask)
        {
            Func<int, int, int, int, torch.Tensor> inner_mask = (batch_idx, head_idx, q_idx, kv_idx) =>
            {
                return packed_sequence_mask[batch_idx, q_idx] == packed_sequence_mask[batch_idx, kv_idx];
            };

            return inner_mask;
        }

        /// <summary>
        /// Pads the `block_sequence_ids` in case the total length is less than `kv_length`.
        /// Usually that happens with `StaticCache` generation or generating without cache.
        /// Pads to the right with `-1`.
        /// </summary>
        /// <param name="block_sequence_ids"></param>
        /// <param name="attention_mask"></param>
        /// <param name="kv_length"></param>
        /// <param name="kv_offset"></param>
        /// <returns></returns>
        public static torch.Tensor maybe_pad_block_sequence_ids(torch.Tensor block_sequence_ids, torch.Tensor attention_mask, long kv_length, long kv_offset)
        {
            var padding_length = kv_length + kv_offset - block_sequence_ids.shape.LastOrDefault();

            if (padding_length > 0)
            {
                block_sequence_ids = nn.functional.pad(block_sequence_ids, pad: (0, padding_length), value: -1);
            }

            return block_sequence_ids;
        }

        /// <summary>
        /// This is an overlay depicting a blockwise masking pattern. Instead of a single
        /// token, each block consists of arbitrary length tokens.In causal setup, each block
        /// can attend to prev block causally and can't attend to future blocks. Within one block
        /// the attention is always bidirectional.
        /// Mostly used in MLLMs when non-text data attends bidirectionally to itself.
        /// </summary>
        /// <param name="block_sequence_ids"></param>
        /// <returns></returns>
        public static Delegate blockwise_overlay(torch.Tensor block_sequence_ids)
        {
            Func<int, int, int, int, torch.Tensor> inner_mask = (batch_idx, head_idx, q_idx, kv_idx) =>
            {
                // Unmask if the q and kv come from same group which is not -1 (i.e. non-text)
                var q_group = block_sequence_ids[batch_idx, q_idx];
                var kv_group = block_sequence_ids[batch_idx, kv_idx];

                return (q_group == kv_group) & (q_group >= 0);
            };

            return inner_mask;
        }

        /// <summary>
        /// Create a standard causal mask based on the attention implementation used (stored in the config). If `past_key_values`
        /// has a hybrid cache structure, this function will return the mask corresponding to one of the "full_attention" layers (to align
        /// to what is needed in the `modeling_xxx.py` files).
        /// </summary>
        /// <param name="config"></param>
        /// <param name="inputs_embeds"></param>
        /// <param name="attention_mask"></param>
        /// <param name="past_key_values"></param>
        /// <param name="position_ids"></param>
        /// <param name="or_mask_function"></param>
        /// <param name="and_mask_function"></param>
        /// <param name="block_sequence_ids"></param>
        /// <param name="layer_idx"></param>
        /// <param name="allow_is_causal_skip"></param>
        /// <returns></returns>
        public static dynamic create_causal_mask(PreTrainedConfig config, torch.Tensor inputs_embeds, torch.Tensor attention_mask, Cache past_key_values,
                                torch.Tensor position_ids = null, dynamic or_mask_function = null, dynamic and_mask_function = null, torch.Tensor block_sequence_ids = null,
                                int? layer_idx = null, bool allow_is_causal_skip = true)
        {
            // Power feature: if `is_causal` is False, then fallback to bi-directional mask for bi-directional attention.
            // It allows to use decoder-only models with bi-directional attention as well
            if (!config.getattr<bool>("is_causal", false))
            {
                return create_bidirectional_mask(
                       config,
                       inputs_embeds,
                       attention_mask,
                       past_key_values: past_key_values,
                       or_mask_function: or_mask_function,
                       and_mask_function: and_mask_function,
                       allow_is_bidirectional_skip: allow_is_causal_skip
                   );
            }

            // If we have a hybrid cache structure, here we want to create the mask for the full layers
            if (layer_idx is null)
            {
                if (past_key_values.hasattr("is_sliding") && past_key_values.is_sliding.Contains(false))
                {
                    layer_idx = past_key_values.is_sliding.IndexOf(false);
                }
                else
                {
                    layer_idx = 0;
                }
            }

            bool early_exit;
            int? packed_sequence_mask;
            long? q_length;
            long? kv_length;
            long? q_offset;
            long? kv_offset;

            (early_exit, attention_mask, packed_sequence_mask, q_length, kv_length, q_offset, kv_offset) = _preprocess_mask_arguments(config, inputs_embeds, attention_mask, past_key_values, position_ids, layer_idx);

            if (early_exit)
            {
                return attention_mask;
            }

            var (batch_size, dtype, device) = (inputs_embeds.shape[0], inputs_embeds.dtype, inputs_embeds.device);
            var mask_factory_function = utils.masking_utils.causal_mask_function;
            var mask_interface = utils.masking_utils.ALL_MASK_ATTENTION_FUNCTIONS.get(config.attn_implementation);

            // Defaulting to using non-vmap based mask creations except when detecting
            // users passing custom mask functions (as we cannot guarantee that they
            // are properly index-based as required by our implementation).
            bool use_vmap = false;

            // Do not allow skip if we are compiling and decoding (but for prefill, we still allow skip to optimize the perfs since
            // prefill is not compiled)
            allow_is_causal_skip = allow_is_causal_skip && !(past_key_values.getattr("is_compileable", false) && q_length == 1);

            // Allow slight deviations from causal mask
            // Note that it is very important to apply this before any other deviations of the mask (such as packed sequence mask,
            // padding mask, etc) as the resulting mask may otherwise not be correct!
            if (or_mask_function is not null)
            {
                mask_factory_function = utils.masking_utils.or_masks(mask_factory_function, or_mask_function);
                allow_is_causal_skip = false;
                use_vmap = true;
            }

            if (and_mask_function is not null)
            {
                mask_factory_function = utils.masking_utils.and_masks(mask_factory_function, and_mask_function);
                allow_is_causal_skip = false;
                use_vmap = true;
            }

            // If we detected packing format or blockwise overlay
            if (packed_sequence_mask is not null)
            {
                mask_factory_function = utils.masking_utils.and_masks(mask_factory_function, utils.masking_utils.packed_sequence_mask_function(packed_sequence_mask));
                allow_is_causal_skip = false;
            }

            if (block_sequence_ids is not null)
            {
                block_sequence_ids = utils.masking_utils.maybe_pad_block_sequence_ids(block_sequence_ids, attention_mask, kv_length.Value, kv_offset.Value);
                mask_factory_function = utils.masking_utils.or_masks(mask_factory_function, utils.masking_utils.blockwise_overlay(block_sequence_ids));
                allow_is_causal_skip = false;
            }

            // We now create the mask
            var causal_mask = mask_interface(
                batch_size: batch_size,
                q_length: q_length,
                kv_length: kv_length,
                q_offset: q_offset,
                kv_offset: kv_offset,
                mask_function: mask_factory_function,
                attention_mask: attention_mask,
                allow_is_causal_skip: allow_is_causal_skip,  // additional kwarg for sdpa
                dtype: dtype,  // Additional kwarg for eager
                config: config,  // Pass the config as well, in case someone wants to easily have their own mask_interface
                use_vmap: use_vmap,  // Short-circuit to non-vmap expansions for the mask
                device: device
            );

            return causal_mask;
        }

        /// <summary>
        /// Perform some common pre-processing of the mask arguments we get from the modeling code. Mostly determine the
        /// key-value length and offsets, and if we should early exit or not.
        /// </summary>
        /// <param name="config"></param>
        /// <param name="inputs_embeds"></param>
        /// <param name="attention_mask"></param>
        /// <param name="past_key_values"></param>
        /// <param name="position_ids"></param>
        /// <param name="layer_idx"></param>
        /// <param name="encoder_hidden_states"></param>
        /// <returns></returns>
        private static (bool, torch.Tensor, int?, long?, long?, long?, long?) _preprocess_mask_arguments(PreTrainedConfig config, torch.Tensor inputs_embeds,
            dynamic attention_mask, Cache past_key_values, torch.Tensor position_ids, int? layer_idx, torch.Tensor encoder_hidden_states = null)
        {
            // If the mask is already 4D, simply return as-is (it was already prepared, or it is custom)
            if ((attention_mask is torch.Tensor /*or BlockMask*/) && attention_mask.shape.Length == 4) ////to do
            {
                return (true, attention_mask, null, null, null, null, null);
            }

            // For TGI/vLLM backends, or other custom attention without equivalent mask creation: we don't need a mask!
            // Note: it's not ideal to check the `_global_mapping` attribute instead of the object itself, however otherwise
            // full graph dynamo tracing (i.e. torch.export or compile with `fullgraph=True`) will fail on Python<3.11
            // with `torch._dynamo.exc.Unsupported: 'inline in skipfiles:Mapping.__contains__ | __contains__, skipped
            // according trace_rules.lookup SKIP_DIRS'` -- can be removed when we require Python>=3.11
            if (!utils.masking_utils.ALL_MASK_ATTENTION_FUNCTIONS.global_mapping.ContainsKey(config.attn_implementation))
            {
                return (true, null, null, null, null, null, null);
            }

            // Move the mask to correct device, and potentially switch dtype for efficiency
            if (attention_mask is not null && attention_mask.ndim == 2)
            {
                attention_mask = (attention_mask as torch.Tensor).to(device: inputs_embeds.device).to_type(ScalarType.Bool);
            }

            var q_length = inputs_embeds.shape[1];
            dynamic q_offset = 0;
            long kv_length = 0;
            long kv_offset = 0;

            // If using a cache, it can give all information about mask sizes based on seen tokens
            if (past_key_values is not null)
            {
                q_offset = past_key_values.get_query_offset(layer_idx.Value);

                // To avoid graph breaks, StaticLayer returns a tensor instead of an int -> this has no impact on the ops, but
                // we need the correct device
                q_offset = q_offset is torch.Tensor ? (q_offset as torch.Tensor).to(inputs_embeds.device) : q_offset;

                (kv_length, kv_offset) = past_key_values.get_mask_sizes(q_length, layer_idx.Value);
            }
            // Otherwise, we infer based on our input
            else
            {
                // 1. Rely on input directly
                if (attention_mask is null)
                {
                    // For encoder-decoders, use encoder_hidden_states to infer kv_length if provided
                    kv_length = encoder_hidden_states is not null ? encoder_hidden_states.shape[1] : q_length;
                    kv_offset = 0;
                }
                // 2. Rely on the mask instead - needed for special cases like prefix tuning in PEFT
                //
                // This is a very unique and special case where an encoder utilizes a cache and expects its length
                // to be accounted for (usually, they should never use a cache). In general, the mask should always
                // match with the input sizes nonetheless (i.e. it does not affect others).
                // Conclusion: "prefix tuning is evil"
                else
                {
                    (kv_length, kv_offset) = (attention_mask.shape.LastOrDefault(), 0);
                }
            }

            // We check the position_ids for potential packed sequence format (only if the 2D attention mask is explicitly None,
            // and we don't have past_key_values, i.e. generally a training setup)
            dynamic packed_sequence_mask = null;

            if (position_ids is not null && attention_mask is null && past_key_values is null)
            {
                var batch_size = inputs_embeds.shape[0];

                // The position ids are sometimes just unsqueezed, without being expanded
                if (batch_size != position_ids.shape[0])
                {
                    position_ids = position_ids.expand(batch_size, -1);
                }

                packed_sequence_mask = utils.masking_utils.find_packed_sequence_indices(position_ids);
            }

            return (false, attention_mask, packed_sequence_mask, q_length, kv_length, q_offset, kv_offset);
        }

        /// <summary>
        /// This function mimics how we create the masks in the `modeling_xxx.py` files, and is used in places like `generate`
        /// in order to easily create the masks in advance, when we compile the forwards with Static caches.
        /// </summary>
        /// <param name="config"></param>
        /// <param name="inputs_embeds"></param>
        /// <param name="attention_mask"></param>
        /// <param name="past_key_values"></param>
        /// <param name="position_ids"></param>
        /// <param name="or_mask_function"></param>
        /// <param name="and_mask_function"></param>
        /// <param name="block_sequence_ids"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public static dynamic create_masks_for_generate(PreTrainedConfig config, torch.Tensor inputs_embeds, torch.Tensor attention_mask, Cache past_key_values,
            torch.Tensor position_ids = null, dynamic or_mask_function = null, dynamic and_mask_function = null, torch.Tensor block_sequence_ids = null,
            Dictionary<string, dynamic> kwargs = null)
        {
            // The attribute resides in the text config for composite models
            var effective_config = config.get_text_config();

            // Prepare the mask args
            var mask_kwargs = new Dictionary<string, dynamic>()
            {
                {"config", effective_config},
                {"inputs_embeds", inputs_embeds},
                {"attention_mask", attention_mask},
                {"past_key_values", past_key_values},
                {"position_ids", position_ids},
                {"or_mask_function", or_mask_function},
                {"and_mask_function", and_mask_function},
                {"block_sequence_ids", block_sequence_ids},
            };

            // If the attribute exists, we need several masks keyed by layer type.
            if (effective_config.hasattr("layer_types"))
            {
                var layer_patterns = effective_config.getattr<List<string>>("layer_types").ToHashSet();

                // Without a registered attention-mask function, defer to the model by returning the raw attention mask
                if (layer_patterns.Any(layer_type => LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING.ContainsKey(layer_type)))
                {
                    return attention_mask;
                }

                var causal_masks = new Dictionary<string, dynamic>();

                foreach (var layer_pattern in layer_patterns)
                {
                    var mask_function = LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING[layer_pattern];

                    // Some layer_pattern may point to several needed mask, e.g. `hybrid`
                    if (ObjectHelper.IsDictionary(mask_function))
                    {
                        foreach (var (actual_pattern, actual_function) in mask_function as Dictionary<string, object>)
                        {
                            // It may already be present depending on the layer_types configuration
                            if (!causal_masks.ContainsKey(actual_pattern))
                            {
                                causal_masks[actual_pattern] = MethodHelper.Invoke(actual_function as Delegate, mask_kwargs.ToDictionary(item => item.Key as dynamic, item => item.Value));
                            }
                        }
                    }
                    else
                    {
                        causal_masks[layer_pattern] = MethodHelper.Invoke(mask_function as Delegate, mask_kwargs.ToDictionary(item => item.Key as dynamic, item => item.Value));
                    }
                }

                return causal_masks;
            }
            // In this case, all layers are sliding
            else if (effective_config.getattr<dynamic>("sliding_window", null) is not null)
            {
                return create_sliding_window_causal_mask(
                    config: mask_kwargs["config"],
                    inputs_embeds: mask_kwargs["inputs_embeds"],
                    attention_mask: mask_kwargs["attention_mask"],
                    past_key_values: mask_kwargs["past_key_values"],
                    position_ids: mask_kwargs["position_ids"],
                    or_mask_function: mask_kwargs["or_mask_function"],
                    and_mask_function: mask_kwargs["and_mask_function"],
                    block_sequence_ids: mask_kwargs["block_sequence_ids"]
                    );
            }
            // In this case, all layers are chunked
            else if (effective_config.getattr<dynamic>("attention_chunk_size", null) is not null)
            {
                return create_chunked_causal_mask(config: mask_kwargs["config"],
                    inputs_embeds: mask_kwargs["inputs_embeds"],
                    attention_mask: mask_kwargs["attention_mask"],
                    past_key_values: mask_kwargs["past_key_values"],
                    position_ids: mask_kwargs["position_ids"],
                    or_mask_function: mask_kwargs["or_mask_function"],
                    and_mask_function: mask_kwargs["and_mask_function"]
                    );
            }

            // All layers use standard causal attention
            return create_causal_mask(config: mask_kwargs["config"],
                    inputs_embeds: mask_kwargs["inputs_embeds"],
                    attention_mask: mask_kwargs["attention_mask"],
                    past_key_values: mask_kwargs["past_key_values"],
                    position_ids: mask_kwargs["position_ids"],
                    or_mask_function: mask_kwargs["or_mask_function"],
                    and_mask_function: mask_kwargs["and_mask_function"],
                    block_sequence_ids: mask_kwargs["block_sequence_ids"]);
        }

        /// <summary>
        /// Create a chunked attention causal mask based on the attention implementation used (stored in the config). This type
        /// of attention pattern was mostly democratized by Llama4.If `past_key_values` has a hybrid cache structure, this
        /// function will return the mask corresponding to one of the "chunked_attention" layers (to align to what is needed in the
        /// `modeling_xxx.py` files).
        /// </summary>
        /// <param name="config"></param>
        /// <param name="inputs_embeds"></param>
        /// <param name="attention_mask"></param>
        /// <param name="past_key_values"></param>
        /// <param name="position_ids"></param>
        /// <param name="or_mask_function"></param>
        /// <param name="and_mask_function"></param>
        /// <param name="layer_idx"></param>
        /// <param name="allow_is_causal_skip"></param>
        /// <returns></returns>
        public static dynamic create_chunked_causal_mask(PreTrainedConfig config, torch.Tensor inputs_embeds, torch.Tensor attention_mask,
            Cache past_key_values, torch.Tensor position_ids = null, dynamic or_mask_function = null, dynamic and_mask_function = null,
            int? layer_idx = null, bool allow_is_causal_skip = true)
        {
            if (layer_idx is null)
            {
                // If we have a hybrid cache structure, here we want to create the mask for the sliding layers
                if (past_key_values.is_sliding.Contains(true))
                {
                    layer_idx = past_key_values.is_sliding.IndexOf(true);
                }
                else
                {
                    layer_idx = 0;
                }
            }

            var result = _preprocess_mask_arguments(config, inputs_embeds, attention_mask, past_key_values, position_ids, layer_idx);

            var early_exit = result.Item1;
            attention_mask = result.Item2;
            var packed_sequence_mask = result.Item3;
            var q_length = result.Item4;
            var kv_length = result.Item5;
            var q_offset = result.Item6;
            var kv_offset = result.Item7;

            if (early_exit)
            {
                return attention_mask;
            }

            var chunk_size = config.getattr<int?>("attention_chunk_size", null);

            if (chunk_size is null)
            {
                throw new ValueError("Could not find an `attention_chunk_size` argument in the config, or it is not set");
            }

            // Raise if using chunked attention on context too large with FA
            if (generic.is_flash_attention_requested(config) && kv_length + kv_offset > chunk_size)
            {
                throw new ValueError("Flash attention cannot handle chunked attention, and the key-value length is larger than the chunk size so the " +
                                     "chunked pattern cannot be respected. You should use another `attn_implementation` when instantiating the model");
            }

            var (batch_size, dtype, device) = (inputs_embeds.shape[0], inputs_embeds.dtype, inputs_embeds.device);

            Tensor left_padding_tokens = null;

            // For chunked attention and batched inputs, we need to take the number of left padding tokens into account
            // to start the chunk from the actual start of the sequence for the padded sequence
            if (attention_mask is not null)
            {
                // Only count the left padding tokens, not all of them
                left_padding_tokens = (attention_mask.cumsum(dim: -1) == torch.zeros_like(attention_mask)).sum(dim: -1);
            }
            else
            {
                left_padding_tokens = torch.zeros(batch_size, device: device, dtype: ScalarType.Int32);
            }

            var mask_factory_function = chunked_causal_mask_function(chunk_size.Value, left_padding_tokens);
            var mask_interface = ALL_MASK_ATTENTION_FUNCTIONS.get(config.attn_implementation);

            // Defaulting to using non-vmap based mask creations except when detecting
            // users passing custom mask functions (as we cannot guarantee that they
            // are properly index-based as required by our implementation).
            bool use_vmap = false;

            // Do not allow skip if we are compiling and decoding (but for prefill, we still allow skip to optimize the perfs since
            // prefill is not compiled)
            allow_is_causal_skip = allow_is_causal_skip && !(past_key_values.is_compileable && q_length == 1);

            // Allow slight deviations from causal mask
            // Note that it is very important to apply this before any other deviations of the mask (such as packed sequence mask,
            // padding mask, etc) as the resulting mask may otherwise not be correct!
            if (or_mask_function is not null)
            {
                mask_factory_function = or_masks(mask_factory_function, or_mask_function);
                allow_is_causal_skip = false;
                use_vmap = true;
            }

            if (and_mask_function is not null)
            {
                mask_factory_function = and_masks(mask_factory_function, and_mask_function);
                allow_is_causal_skip = false;
                use_vmap = true;
            }

            // If we detected packing format
            if (packed_sequence_mask is not null)
            {
                mask_factory_function = and_masks(mask_factory_function, packed_sequence_mask_function(packed_sequence_mask));
                allow_is_causal_skip = false;
            }

            // We now create the mask
            var causal_mask = mask_interface(
                            batch_size: batch_size,
                            q_length: q_length,
                            kv_length: kv_length,
                            q_offset: q_offset,
                            kv_offset: kv_offset,
                            mask_function: mask_factory_function,
                            attention_mask: attention_mask,
                            allow_is_causal_skip: allow_is_causal_skip,  // additional kwarg for sdpa
                            local_size: chunk_size,  // Additional kwarg for sdpa
                            dtype: dtype,  // Additional kwarg for eager
                            config: config,  // Pass the config as well, in case someone wants to easily have their own mask_interface
                            use_vmap: use_vmap,  // Short-circuit to non-vmap expansions for the mask
                            device: device);

            return causal_mask;
        }

        /// <summary>
        /// This return the mask_function function to create a chunked attention mask.
        /// </summary>
        /// <param name="chunk_size"></param>
        /// <param name="left_padding"></param>
        /// <returns></returns>
        public static Delegate chunked_causal_mask_function(int chunk_size, torch.Tensor left_padding)
        {
            return and_masks(chunked_overlay(chunk_size, left_padding), causal_mask_function);
        }

        public static Delegate chunked_overlay(int chunk_size, torch.Tensor left_padding)
        {
            Func<int, int, int, int, bool> inner_mask = (batch_idx, head_idx, q_idx, kv_idx) =>
            {
                return (torch.floor((kv_idx - left_padding[batch_idx]) / chunk_size).equal(torch.floor((q_idx - left_padding[batch_idx]) / chunk_size))).item<bool>();
            };

            return inner_mask;
        }

        /// <summary>
        /// Create a sliding window causal mask based on the attention implementation used (stored in the config). This type
        /// of attention pattern was mostly democratized by Mistral.If `past_key_values` has a hybrid cache structure, this
        /// function will return the mask corresponding to one of the "sliding_attention" layers (to align to what is needed in the
        /// `modeling_xxx.py` files).
        /// </summary>
        /// <param name="conig"></param>
        /// <param name="inputs_embeds"></param>
        /// <param name="attention_mask"></param>
        /// <param name="past_key_values"></param>
        /// <param name="position_ids"></param>
        /// <param name="or_mask_function"></param>
        /// <param name="and_mask_function"></param>
        /// <param name="block_sequence_ids"></param>
        /// <param name="layer_idx"></param>
        /// <param name="allow_is_causal_skip"></param>
        /// <returns></returns>
        public static dynamic create_sliding_window_causal_mask(PreTrainedConfig config, torch.Tensor inputs_embeds, torch.Tensor attention_mask, Cache past_key_values,
            torch.Tensor position_ids = null, dynamic or_mask_function = null, dynamic and_mask_function = null, torch.Tensor block_sequence_ids = null, int? layer_idx = null,
            bool allow_is_causal_skip = true)
        {
            // Power feature: if `is_causal` is False, then fallback to bi-directional mask for bi-directional attention
            // It allows to use decoder-only models with bi-directional attention as well
            if (!config.getattr<bool>("is_causal", true))
            {
                return create_bidirectional_sliding_window_mask(
                       config,
                       inputs_embeds,
                       attention_mask,
                       past_key_values: past_key_values,
                       or_mask_function: or_mask_function,
                       and_mask_function: and_mask_function,
                       allow_is_bidirectional_skip: allow_is_causal_skip
                   );
            }

            // If we have a hybrid cache structure, here we want to create the mask for the sliding layers
            if (layer_idx is null)
            {
                if (past_key_values.is_sliding.Contains(true))
                {
                    layer_idx = past_key_values.is_sliding.IndexOf(true);
                }
                else
                {
                    layer_idx = 0;
                }
            }

            var result = _preprocess_mask_arguments(config, inputs_embeds, attention_mask, past_key_values, position_ids, layer_idx);
            var early_exit = result.Item1;
            attention_mask = result.Item2;
            var packed_sequence_mask = result.Item3;
            var q_length = result.Item4;
            var kv_length = result.Item5;
            var q_offset = result.Item6;
            var kv_offset = result.Item7;

            if (early_exit)
            {
                return attention_mask;
            }

            var sliding_window = config.getattr<dynamic>("sliding_window", null);

            if (sliding_window is null)
            {
                throw new ValueError("Could not find a `sliding_window` argument in the config, or it is not set");
            }

            var (batch_size, dtype, device) = (inputs_embeds.shape[0], inputs_embeds.dtype, inputs_embeds.device);
            var mask_factory_function = sliding_window_causal_mask_function(sliding_window);
            var mask_interface = ALL_MASK_ATTENTION_FUNCTIONS.get(config.attn_implementation);

            // Defaulting to using non-vmap based mask creations except when detecting
            // users passing custom mask functions (as we cannot guarantee that they
            // are properly index-based as required by our implementation).
            var use_vmap = false;

            // Do not allow skip if we are compiling and decoding (but for prefill, we still allow skip to optimize the perfs since
            // prefill is not compiled)
            allow_is_causal_skip = allow_is_causal_skip && !(past_key_values.is_compileable && q_length == 1);

            // Allow slight deviations from causal mask
            // Note that it is very important to apply this before any other deviations of the mask (such as packed sequence mask,
            // padding mask, etc) as the resulting mask may otherwise not be correct!
            if (or_mask_function is not null)
            {
                mask_factory_function = or_masks(mask_factory_function, or_mask_function);
                allow_is_causal_skip = false;
                use_vmap = true;
            }

            if (and_mask_function is not null)
            {
                mask_factory_function = and_masks(mask_factory_function, and_mask_function);
                allow_is_causal_skip = false;
                use_vmap = true;
            }

            // If we detected packing format or blockwise overlay
            if (packed_sequence_mask is not null)
            {
                mask_factory_function = and_masks(mask_factory_function, packed_sequence_mask_function(packed_sequence_mask));
                allow_is_causal_skip = false;
            }

            if (block_sequence_ids is not null)
            {
                block_sequence_ids = maybe_pad_block_sequence_ids(block_sequence_ids, attention_mask, kv_length.Value, kv_offset.Value);
                mask_factory_function = or_masks(mask_factory_function, blockwise_overlay(block_sequence_ids));
                allow_is_causal_skip = false;
            }

            // We now create the mask
            var causal_mask = mask_interface(
                                batch_size: batch_size,
                                q_length: q_length,
                                kv_length: kv_length,
                                q_offset: q_offset,
                                kv_offset: kv_offset,
                                mask_function: mask_factory_function,
                                attention_mask: attention_mask,
                                allow_is_causal_skip: allow_is_causal_skip,  // additional kwarg for sdpa
                                local_size: sliding_window,  // Additional kwarg for sdpa
                                dtype: dtype,  // Additional kwarg for eager
                                config: config,  // Pass the config as well, in case someone wants to easily have their own mask_interface
                                use_vmap: use_vmap,  // Short-circuit to non-vmap expansions for the mask
                                device: device);

            return causal_mask;
        }

        /// <summary>
        /// This return the mask_function function to create a sliding window mask.
        /// </summary>
        /// <param name="sliding_window"></param>
        /// <returns></returns>
        public static Delegate sliding_window_causal_mask_function(int sliding_window)
        {
            return and_masks(sliding_window_overlay(sliding_window), causal_mask_function);
        }

        /// <summary>
        /// This is an overlay depicting a sliding window pattern. Add it on top of a causal mask for a proper sliding
        /// window mask.
        /// </summary>
        /// <param name="sliding_window"></param>
        /// <returns></returns>
        public static Delegate sliding_window_overlay(int sliding_window)
        {
            Func<int, int, int, int, bool> inner_mask = (batch_idx, head_idx, q_idx, kv_idx) =>
            {
                return kv_idx > q_idx - sliding_window;
            };

            return inner_mask;
        }

        /// <summary>
        /// Create a standard bidirectional sliding window mask based on the attention implementation used (stored in the config).
        /// </summary>
        /// <param name="config"></param>
        /// <param name="inputs_embeds"></param>
        /// <param name="attention_mask"></param>
        /// <param name="past_key_values"></param>
        /// <param name="position_ids"></param>
        /// <param name="or_mask_function"></param>
        /// <param name="and_mask_function"></param>
        /// <param name="block_sequence_ids"></param>
        /// <param name="layer_idx"></param>
        /// <param name="allow_is_bidirectional_skip"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public static torch.Tensor create_bidirectional_sliding_window_mask(PreTrainedConfig config, torch.Tensor inputs_embeds, torch.Tensor attention_mask,
            torch.Tensor encoder_hidden_states = null, Cache past_key_values = null, dynamic or_mask_function = null, dynamic and_mask_function = null, torch.Tensor block_sequence_ids = null, int? layer_idx = null,
            bool allow_is_bidirectional_skip = true, Dictionary<string, dynamic> kwargs = null)
        {
            // If we have a hybrid cache structure, here we want to create the mask for the sliding layers
            if (past_key_values.is_sliding.Contains(true))
            {
                layer_idx = past_key_values.is_sliding.IndexOf(true);
            }
            else
            {
                layer_idx = 0;
            }

            // We ignore a few irrelevant arguments at the end as we do not have a (growing) cache here
            var result = _preprocess_mask_arguments(config, inputs_embeds, attention_mask, past_key_values, null, layer_idx, encoder_hidden_states);

            var early_exit = result.Item1;
            attention_mask = result.Item2;
            var q_length = result.Item4;
            var kv_length = result.Item5;
            var q_offset = result.Item6;
            var kv_offset = result.Item7;

            if (early_exit)
            {
                return attention_mask;
            }

            var sliding_window = config.getattr<dynamic>("sliding_window", null);

            if (sliding_window is null)
            {
                throw new ValueError("Could not find a `sliding_window` argument in the config, or it is not set");
            }

            var embeds = encoder_hidden_states is not null ? encoder_hidden_states : inputs_embeds;

            var batch_size = embeds.shape[0];
            var dtype = embeds.dtype;

            // Use `inputs_embeds.device` to stay consistent with `_preprocess_mask_arguments`, which moves the 2D
            // `attention_mask` to that device. In model parallel setups, `encoder_hidden_states` may live on a different
            // device than `inputs_embeds` (e.g. cross-attention from a decoder to encoder states).
            var device = inputs_embeds.device;
            var mask_factory_function = sliding_window_bidirectional_mask_function(sliding_window);
            var mask_interface = ALL_MASK_ATTENTION_FUNCTIONS.get(config.attn_implementation);

            var use_vmap = false;

            if (or_mask_function is not null)
            {
                mask_factory_function = or_masks(mask_factory_function, or_mask_function);
                allow_is_bidirectional_skip = false;
                use_vmap = true;
            }

            if (and_mask_function is not null)
            {
                mask_factory_function = and_masks(mask_factory_function, and_mask_function);
                allow_is_bidirectional_skip = false;
                use_vmap = true;
            }

            attention_mask = mask_interface(
                            batch_size: batch_size,
                            q_length: q_length,
                            kv_length: kv_length,
                            q_offset: q_offset,
                            kv_offset: kv_offset,
                            mask_function: mask_factory_function,
                            attention_mask: attention_mask,
                            allow_is_causal_skip: false,
                            allow_is_bidirectional_skip: allow_is_bidirectional_skip,
                            local_size: sliding_window,  // Additional kwarg for sdpa
                            dtype: dtype,  // Additional kwarg for eager
                            config: config,  // Pass the config as well, in case someone wants to easily have their own mask_interface
                            use_vmap: use_vmap,  // Short-circuit to non-vmap expansions for the mask
                            device: device);

            return attention_mask;
        }

        /// <summary>
        /// This return the mask_function function to create a bidirectional sliding window mask.
        /// </summary>
        /// <param name="sliding_window"></param>
        /// <returns></returns>
        public static Delegate sliding_window_bidirectional_mask_function(int sliding_window)
        {
            return and_masks(sliding_window_bidirectional_overlay(sliding_window), bidirectional_mask_function);
        }

        /// <summary>
        /// This is an overlay depicting a bidirectional sliding window pattern.
        /// </summary>
        /// <param name="sliding_window"></param>
        /// <returns></returns>
        public static Delegate sliding_window_bidirectional_overlay(int sliding_window)
        {
            // A token can attend to any other token if their absolute distance is within
            // the (inclusive) sliding window size (distance <= sliding_window).
            Func<int, int, int, int, bool> inner_mask = (batch_idx, head_idx, q_idx, kv_idx) =>
            {
                return Math.Abs(q_idx - kv_idx) <= sliding_window;
            };

            return inner_mask;
        }
    }
}
