using NumSharp;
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
    /// A static cache layer that stores the key and value states as static tensors of shape
    /// `[batch_size, num_heads, min(max_cache_len, sliding_window), head_dim]`. It lazily allocates its full backing
    /// tensors, and then mutates them in-place.Built for `torch.compile` support.
    /// </summary>
    public class StaticSlidingWindowLayer : StaticLayer
    {
        public bool is_sliding { get; set; } = true;
        public long cumulative_length_int { get; set; }

        public StaticSlidingWindowLayer(long max_cache_len, int sliding_window, Dictionary<string, dynamic> kwargs = null) :
            base(max_cache_len: Math.Min(sliding_window, max_cache_len), kwargs: kwargs)
        {
            var effective_max_cache_len = Math.Min(sliding_window, max_cache_len);

            // Here, to avoid data-dependent control flows, we also need to use a python int to keep track of the cumulative length
            this.cumulative_length_int = 0;
        }

        public override (torch.Tensor, torch.Tensor) update(torch.Tensor key_states, torch.Tensor value_states, List<dynamic> args = null, Dictionary<string, dynamic> kwargs = null)
        {
            // Lazy initialization
            if (!this.is_initialized)
            {
                this.lazy_initialization(key_states, value_states);
            }

            var kv_length = key_states.shape.TakeLast(2).FirstOrDefault();
            var current_length = this.cumulative_length_int;
            var is_full = current_length >= this.max_cache_len;

            // Update it now that we saved the value above
            this.cumulative_length_int += kv_length;

            torch.Tensor full_key_states = null;
            torch.Tensor full_value_states = null;

            if (is_full)
            {
                // In general, we should use a much simpler `cat` here as well, independently of the states size. However,
                // dynamo is currently bugged when doing it - see https://github.com/pytorch/pytorch/issues/159855 for more details
                if (key_states.shape.TakeLast(2).FirstOrDefault() == 1)
                {
                    // Roll all values to the left by 1 position
                    var new_keys = this.keys.roll(-1, dims: -2);
                    var new_values = this.values.roll(-1, dims: -2);

                    // Overwrite the last position with new states
                    // (note: very important to use a tensor to index here, see https://github.com/pytorch/pytorch/issues/159855)
                    var index = torch.tensor([-1], dtype: torch.int32, device: this.device);

                    new_keys[TensorIndex.Colon, TensorIndex.Colon, index] = key_states;
                    new_values[TensorIndex.Colon, TensorIndex.Colon, index] = value_states;

                    // Copy back into `this` (do not just assign again) in order to keep the static dynamo address
                    this.keys.copy_(new_keys);
                    this.values.copy_(new_values);

                    // Very important to return the `this` tensors here, as they have the static dynamo address
                    return (this.keys, this.values);
                }
                // Already full but using more than 1 new token (e.g. prefill caching, chat continuation, etc...)
                else
                {
                    full_key_states = torch.cat([this.keys[TensorIndex.Colon, TensorIndex.Colon, 1.., TensorIndex.Colon], key_states], dim: -2);
                    full_value_states = torch.cat([this.values[TensorIndex.Colon, TensorIndex.Colon, 1.., TensorIndex.Colon], value_states], dim: -2);
                }
            }
            // Not yet full, but becoming full on this update
            else if (current_length + kv_length > this.max_cache_len)
            {
                // Fast prefill path, no need to cat() in this case, as the cache is currently empty
                if (current_length == 0)
                {
                    full_key_states = key_states;
                    full_value_states = value_states;
                }
                else
                {
                    full_key_states = torch.cat([this.keys[TensorIndex.Colon, TensorIndex.Colon, ..(int)current_length, TensorIndex.Colon], key_states], dim: -2);
                    full_value_states = torch.cat([this.values[TensorIndex.Colon, TensorIndex.Colon, ..(int)current_length, TensorIndex.Colon], value_states], dim: -2);
                }
            }
            else
            {
                // Note: very important to use the tensor version of the cumulative length here, as otherwise cudagraphs
                // (triggered by mode="reduced_overhead") will lead to random crashes, as the int would be overwritten
                var cache_position = torch.arange(kv_length, device: this.device) + this.cumulative_length;

                try
                {
                    this.keys.index_copy_(2, cache_position, key_states);
                    this.values.index_copy_(2, cache_position, value_states);
                }
                catch (Exception ex)
                {
                    this.keys[TensorIndex.Colon, TensorIndex.Colon, cache_position] = key_states;
                    this.values[TensorIndex.Colon, TensorIndex.Colon, cache_position] = value_states;
                }

                // Update the tensor version of the length in-place (we don't need to update it if we are already outside
                // of this branch, as we don't need the tensor anymore)
                this.cumulative_length.add_(kv_length);

                // Very important to return the `this` tensors here, as they have the static dynamo address
                return (this.keys, this.values);
            }

            // We only cache the last `sliding_window` tokens
            this.keys.copy_(full_key_states[TensorIndex.Colon, TensorIndex.Colon, ^(int)this.max_cache_len.., TensorIndex.Colon]);
            this.values.copy_(full_value_states[TensorIndex.Colon, TensorIndex.Colon, ^(int)this.max_cache_len.., TensorIndex.Colon]);

            // we should return the whole states instead of `this.keys/values` here, as otherwise we lose some context
            return (full_key_states, full_value_states);
        }

        public override (long, long) get_mask_sizes(long query_length)
        {
            var sliding_window = this.max_cache_len;
            var is_full = this.cumulative_length_int >= this.max_cache_len;

            var kv_offset = Math.Max(this.cumulative_length_int - sliding_window + 1, 0);

            long kv_length = 0;

            // The cache is already full
            if (is_full)
            {
                kv_length = sliding_window + query_length - 1;
            }
            // Not yet full, but becoming full on this update
            else if(this.cumulative_length_int + query_length > sliding_window)
            {
                kv_length = this.cumulative_length_int + query_length;
            }
            // Here the Cache is still smaller than the local size, but we return the local size as it's static
            else
            {
                kv_length = sliding_window;
            }

            return (kv_length, kv_offset);
        }

        public override long get_seq_length()
        {
            return this.cumulative_length_int;
        }

        public override void reset()
        {
            base.reset();

            this.cumulative_length_int = 0;
        }
    }
}
