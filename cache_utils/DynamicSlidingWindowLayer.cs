using PyException.common;
using System;
using System.Collections.Generic;
using System.Text;
using TorchSharp;
using TorchSharp.Modules;
using static Tensorboard.TensorShapeProto.Types;
using static TorchSharp.torch;

namespace TransformersSharp.cache_utils
{
    /// <summary>
    /// A cache layer that grows dynamically as more tokens are generated, up until the sliding window size.
    /// It stores the key and value states as tensors of shape `[batch_size, num_heads, min(seq_len, sliding_window), head_dim]`.
    /// </summary>
    public class DynamicSlidingWindowLayer : DynamicLayer
    {
        private torch.Tensor _sliding_window_tensor = null;

        public override bool is_sliding { get; set; } = true;
        public int sliding_window { get; set; }
        public bool record_past { get; set; }

        public DynamicSlidingWindowLayer(int sliding_window, Dictionary<string, dynamic> kwargs = null) : base(kwargs)
        {
            this.sliding_window = sliding_window;
            this.cumulative_length = 0;
            this._sliding_window_tensor = torch.tensor(this.sliding_window, dtype: torch.@long);
            this.record_past = false;
        }

        /// <summary>
        /// Calling this function will activate past state recording, meaning that a call to `update` will wait for a call to `crop`
        /// before restricting the size of the `k/v_states` to `sliding_window`, to be able to retrieve previous full states.
        /// </summary>
        public void activate_past_recording()
        {
            this.record_past = true;
        }

        public override void lazy_initialization(torch.Tensor key_states, torch.Tensor value_states)
        {
            base.lazy_initialization(key_states, value_states);

            this._sliding_window_tensor = this._sliding_window_tensor.to(this.device);
        }

        public override (torch.Tensor, torch.Tensor) update(torch.Tensor key_states, torch.Tensor value_states, List<dynamic> args = null, Dictionary<string, dynamic> kwargs = null)
        {
            // Lazy initialization
            if(!this.is_initialized)
            {
                this.lazy_initialization(key_states, value_states);
            }

            this.cumulative_length += key_states.shape.SkipLast(1).LastOrDefault();

            // Compute the full states
            var full_key_states = torch.cat([this.keys, key_states], dim: -2);
            var full_value_states = torch.cat([this.values, value_states], dim: -2);

            // Only cache the last `this.sliding_window - 1` tokens (or all of them if lower than that)
            if(!this.record_past)
            {
                this.keys = full_key_states[TensorIndex.Colon, TensorIndex.Colon, ^(this.sliding_window + 1).., TensorIndex.Colon];
                this.values = full_value_states[TensorIndex.Colon, TensorIndex.Colon, ^(this.sliding_window + 1).., TensorIndex.Colon];
            }
            // If we record the past, we keep them all for now, and they'll be restricted to the window size in `crop`
            else
            {
                this.keys = full_key_states;
                this.values = full_value_states;
            }

            // Return the full states
            return (full_key_states, full_value_states);
        }

        public override (long, long) get_mask_sizes(long query_length)
        {
            var is_full = this.cumulative_length >= this.sliding_window;

            var kv_offset = max(this.cumulative_length - this.sliding_window + 1, 0);

            var kv_length = 0l;

            if (is_full)
            {
                kv_length = this.sliding_window - 1 + query_length;
            }
            else
            {
                kv_length = this.cumulative_length + query_length;
            }

            return (kv_length, kv_offset);
        }

        public override long get_seq_length()
        {
            return this.cumulative_length;
        }

        public override long get_max_length()
        {
            return this.sliding_window;
        }

        /// <summary>
        /// Remove `tokens_to_remove` tokens from the current cache layer. This will also restrict the size of the cached states back to their
        /// minimal working size, i.e. `sliding_window - 1` if they reached the sliding window length. This means that `crop(0)` will not
        /// necessarily always be a no-op, as it may still remove useless states (i.e. states that are not needed for the next `forward`).
        /// </summary>
        /// <param name="tokens_to_remove"></param>
        public override void crop(long tokens_to_remove)
        {
            // If we are beyond the sliding window, we need to be more careful
            if(this.get_seq_length() >= this.sliding_window)
            {
                if(!this.record_past)
                {
                    throw new RuntimeError("`crop` was called, but the current layer does not track past states, and the sliding window size was already " +
                        "reached. Call `activate_past_recording` before `crop` to be able to rollback the cache.");
                }

                if(tokens_to_remove > 0)
                {
                    throw new RuntimeError("Once the sliding window size has been reached, `DynamicSlidingWindowLayer` can only be cropped by passing a " +
                        "negative int, to specify how many tokens to remove");
                }

                // In this case, simply restrict the size back to sliding window without cropping
                if(tokens_to_remove == 0)
                {
                    this.keys = this.keys[TensorIndex.Colon, TensorIndex.Colon, ^(this.sliding_window + 1).., TensorIndex.Colon];
                    this.values = this.values[TensorIndex.Colon, TensorIndex.Colon, ^(this.sliding_window + 1).., TensorIndex.Colon];
                }
                // In this case, we crop and restrict the size back to the sliding window if still larger
                else
                {
                    tokens_to_remove = Math.Abs(tokens_to_remove);
                    this.keys = this.keys[TensorIndex.Colon, TensorIndex.Colon, (int)(-this.sliding_window + 1 - tokens_to_remove) .. ^(int)tokens_to_remove, TensorIndex.Colon];
                    this.values = this.values[TensorIndex.Colon, TensorIndex.Colon, (int)(-this.sliding_window + 1 - tokens_to_remove) .. ^(int)tokens_to_remove, TensorIndex.Colon];
                    this.cumulative_length = this.cumulative_length - tokens_to_remove;
                }
            }
            // If we did not reach the sliding window, we can do the same as for a full attention layer
            else
            {
                base.crop(tokens_to_remove);

                this.cumulative_length = this.keys.shape.SkipLast(1).LastOrDefault();
            }
        }       
    }
}
