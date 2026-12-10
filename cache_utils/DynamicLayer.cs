using NumSharp;
using SharpUtility.Helper;
using System;
using System.Collections.Generic;
using System.Text;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.tokenization;
using static Tensorboard.TensorShapeProto.Types;
using static TorchSharp.torch;

namespace TransformersSharp.cache_utils
{
    /// <summary>
    /// A cache layer that grows dynamically as more tokens are generated. This is the default for generative models.
    /// It stores the key and value states as tensors of shape `[batch_size, num_heads, seq_len, head_dim]`.
    /// </summary>
    public class DynamicLayer : CacheLayerMixin
    {
        public virtual bool is_sliding { get; set; }
        public override bool is_croppable { get; set; } = true;

        public DynamicLayer(Dictionary<string, dynamic> kwargs = null):base(kwargs)
        {

        }

        public override (long, long) get_mask_sizes(long query_length)
        {
            var kv_offset = 0;
            var kv_length = this.get_seq_length() + query_length;
            return (kv_length, kv_offset);
        }

        public override long get_max_length()
        {
            return -1;
        }

        public override long get_seq_length()
        {
            if(!this.is_initialized || this.keys.numel() == 0)
            {
                return 0;
            }

            return this.keys.shape.SkipLast(1).LastOrDefault();
        }

        public override void lazy_initialization(torch.Tensor key_states, torch.Tensor value_states)
        {
            this.dtype = key_states.dtype;
            this.device = key_states.device;
            this.keys = torch.tensor(new float[] { }, dtype : this.dtype, device : this.device);
            this.values = torch.tensor(new float[] { }, dtype : this.dtype, device : this.device);
            this.is_initialized = true;
        }

        public override (torch.Tensor, torch.Tensor) update(torch.Tensor key_states, torch.Tensor value_states, List<dynamic> args = null, Dictionary<string, dynamic> kwargs = null)
        {
            // Lazy initialization
            if(!this.is_initialized)
            {
                this.lazy_initialization(key_states, value_states);
            }

            this.keys = torch.cat([this.keys, key_states], dim: -2);
            this.values = torch.cat([this.values, value_states], dim: -2);

            return (this.keys, this.values);
        }

        /// <summary>
        /// Remove `tokens_to_remove` tokens from the current cache layer.
        /// </summary>
        /// <param name="tokens_to_remove"></param>
        public virtual void crop(long tokens_to_remove)
        {
            // Legacy path: `tokens_to_remove` represents the final absolute size that the cache should have
            if(tokens_to_remove > 0)
            {
                LogHelper.LogWarnning("Calling `crop` with a positive value is deprecated and will be removed in version 5.18. Please use a negative " +
                    "integer to remove that number of tokens from the cache instead.");

                var current_length = this.get_seq_length();

                // If the absolute value requested is larger than current length, just do nothing
                if (tokens_to_remove >= current_length)
                {
                    return;
                }
                else
                {
                    tokens_to_remove = this.get_seq_length() - tokens_to_remove;
                }
            }

            // Nothing to do in this case
            if(tokens_to_remove == 0)
            {
                return;
            }

            // Crop the cache
            this.keys = this.keys[TensorIndex.Ellipsis, ..^(int)Math.Abs(tokens_to_remove), TensorIndex.Colon];
            this.values = this.values[TensorIndex.Ellipsis, ..^(int)Math.Abs(tokens_to_remove), TensorIndex.Colon];
        }

        /// <summary>
        /// Repeat the cache `repeats` times in the batch dimension.
        /// </summary>
        /// <param name="repeats"></param>
        public virtual void batch_repeat_interleave(int repeats)
        {
            if(this.get_seq_length() > 0)
            {
                this.keys = this.keys.repeat_interleave(repeats, dim : 0);
                this.values = this.values.repeat_interleave(repeats, dim : 0);
            }
        }

        /// <summary>
        /// Only keep the `indices` in the batch dimension of the cache.
        /// </summary>
        /// <param name="indices"></param>
        public virtual void batch_select_indices(torch.Tensor indices)
        {
            if(this.get_seq_length() > 0)
            {
                this.keys = this.keys[indices, TensorIndex.Ellipsis];
                this.values = this.values[indices, TensorIndex.Ellipsis];
            }
        }
    }
}
