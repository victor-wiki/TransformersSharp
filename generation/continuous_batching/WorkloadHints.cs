using NumSharp;
using SharpUtility.Helper;
using TorchSharp;
using TransformersSharp.configuration_utils;
using static TorchSharp.torch;

namespace TransformersSharp.generation.continuous_batching
{
    /// <summary>
    /// A tiny dataclass containing hints to help choose good continuous batching defaults
    /// </summary>
    public class WorkloadHints
    {
        public int max_prompt_length { get; set; }
        public int max_generated_length { get; set; }
        public int num_requests { get; set; }

        /// <summary>
        /// Checks if attention mask is needed for the given (config).
        /// </summary>
        /// <param name="config"></param>
        /// <returns></returns>
        public bool attn_mask_is_needed(PreTrainedConfig config)
        {
            return ArrayHelper.GetArray("paged|eager", "paged|sdpa").Contains(config.attn_implementation as string);
        }

        /// <summary>
        /// Return the smallest multiple of (interval_size) >= (size), capped at (max_value).
        /// </summary>
        /// <param name="interval_size"></param>
        /// <param name="max_value"></param>
        /// <returns></returns>
        public int pad_to_interval(int size, int interval_size, int max_value)
        {
            if (interval_size <= 0)
            {
                return max_value;
            }

            var padded = size > 0 ? (int)Math.Ceiling(size * 1.0f / interval_size) * interval_size : interval_size;

            return Math.Min(padded, max_value);
        }

        /// <summary>
        /// Return the smallest power of 2 >= (value), capped at (max_value). If a minimum value is provided, the value is at
        /// least padded to that value.
        /// </summary>
        /// <param name="value"></param>
        /// <param name="max_value"></param>
        /// <param name="min_value"></param>
        /// <returns></returns>
        public int pad_to_pow2(int value, int max_value, int min_value = 0)
        {
            value = Math.Max(value, Math.Max(1, min_value));
            var padded = (int)Math.Pow(2, (int)(Math.Ceiling(Math.Log2(value))));

            return Math.Min(padded, max_value);
        }

        public int aligned_divide(int x, int divide_by, int align_to)
        {
            x = (int)(Math.Ceiling(x * 1.0 / divide_by));

            if (x % align_to != 0)
            {
                x += align_to - (x % align_to);
            }

            return x;
        }

        /// <summary>
        /// Builds an attention mask inplace using the cumulative seqlens of the query and key. If given a sliding window, it
        /// will also apply a sliding window mask on top. The attention mask is not boolean, it uses zeroes and -inf (or its
        /// equivalent) so it's more of an attention score bias tensor.
        /// The attention mask is a block-diagonal matrix, with each block an attention mask for a single query - key pair.
        /// Each of those block is built from a causal mask and, if there is a sliding window, a sliding window mask.
        /// </summary>
        /// <param name="attention_mask"></param>
        /// <param name="cumulative_seqlens_q"></param>
        /// <param name="cumulative_seqlens_k"></param>
        /// <param name="sliding_window"></param>
        public void build_attention_mask(torch.Tensor attention_mask, List<int> cumulative_seqlens_q, List<int> cumulative_seqlens_k, int sliding_window = 1)
        {
            var min_value = torch.finfo(attention_mask.dtype).min;

            foreach (var i in RangeHelper.GetRange(cumulative_seqlens_q.Count - 1))
            {
                var seqlen_q = cumulative_seqlens_q[i + 1] - cumulative_seqlens_q[i];
                var seqlen_k = cumulative_seqlens_k[i + 1] - cumulative_seqlens_k[i];

                int causal_diagonal = 0;

                if (seqlen_q < seqlen_k && seqlen_q >= 1)
                {
                    causal_diagonal = seqlen_k - seqlen_q + 1;
                }
                else
                {
                    causal_diagonal = 1;
                }

                var query_range = TensorIndex.Slice(cumulative_seqlens_q[i], cumulative_seqlens_q[i + 1]);
                var key_range = TensorIndex.Slice(cumulative_seqlens_k[i], cumulative_seqlens_k[i + 1]);

                // Apply causal mask
                var minus_inf = torch.full(
                    attention_mask[TensorIndex.Ellipsis, query_range, key_range].shape,
                    min_value,
                    dtype : attention_mask.dtype,
                    device : attention_mask.device
                );

                var masked = torch.triu(minus_inf, diagonal: causal_diagonal);

                // Apply sliding window mask if needed
                if(sliding_window > 1)
                {
                    var sliding_diagonal = seqlen_k - seqlen_q - sliding_window;
                    masked += torch.tril(minus_inf, diagonal: sliding_diagonal);
                }

                // Replace in attention mask
                attention_mask[TensorIndex.Ellipsis, query_range, key_range] = masked;
            }
        }

        /// <summary>
        /// A utility function to create a list of FutureRequestStates for the warmup of CB.
        /// </summary>
        /// <param name="num"></param>
        /// <param name="status"></param>
        /// <param name="num_q_tokens"></param>
        /// <param name="max_kv_read"></param>
        /// <param name="cache"></param>
        /// <returns></returns>
        public List<FutureRequestState> create_warmup_future_states(int num, RequestStatus status, int num_q_tokens, int max_kv_read, dynamic cache)
        {
            // Setup
            var request_ids = RangeHelper.GetRange(num).Select(i => $"__warmup_{status.ToString()}_{i}__").ToList();

            var total_tokens = num_q_tokens + max_kv_read;
            var blocks_needed = Math.Ceiling(total_tokens / cache.block_size);

            // Main loop
            var future_states = new List<FutureRequestState>();

            foreach(var req_id in request_ids)
            {
                var state = new RequestState() { request_id = req_id, initial_tokens =Enumerable.Repeat(0 , total_tokens).ToList(), max_new_tokens = 1 };
                
                state._status = status;  // bypass the property setter to avoid the lifecycle side effects
                state.tokens_to_process = Enumerable.Repeat(0, num_q_tokens).ToList();
                state.position_offset = max_kv_read;

                // Stop if allocation fails for any request
                var allocated = cache.allocate_blocks(blocks_needed, state.request_id, 0);

                if (allocated is null)
                {
                    return future_states;
                }

                future_states.Add(new FutureRequestState(state, has_new_token : true, complete_blocks : 0, query_length : num_q_tokens ));
            }

            return future_states;
        }
    }
}
