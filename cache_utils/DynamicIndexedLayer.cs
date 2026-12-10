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
    /// A cache layer that extends `DynamicLayer` with an extra indexer key cache for Dynamic Sparse Attention (DSA)
    /// models (e.g. GLM MoE DSA, DeepSeek V32).
    /// 
    /// The main K/V cache stores tensors of shape `[batch_size, num_heads, seq_len, head_dim]` (inherited).
    /// The indexer key cache stores a tensor of shape `[batch_size, seq_len, index_head_dim]` (3D, single-head).
    /// </summary>
    public class DynamicIndexedLayer : DynamicLayer
    {
        public torch.Tensor indexer_keys { get; set; }
        public bool is_indexer_initialized { get; set; }
        public ScalarType? indexer_dtype { get; set; }
        public Device? indexer_device { get; set; }

        public DynamicIndexedLayer(Dictionary<string, dynamic> kwargs = null) : base(kwargs)
        {

        }

        public void lazy_initialization_indexer(torch.Tensor indexer_key_states)
        {
            this.indexer_dtype = indexer_key_states.dtype;
            this.indexer_device = indexer_key_states.device;
            this.indexer_keys = torch.tensor(new float[] { }, dtype: this.indexer_dtype, device: this.indexer_device);
            this.is_indexer_initialized = true;
        }

        /// <summary>
        /// Update the indexer key cache by concatenation, and return the full indexer keys.
        /// </summary>
        /// <param name="indexer_key_states"></param>
        /// <returns></returns>
        public torch.Tensor update_indexer(torch.Tensor indexer_key_states)
        {
            if (!this.is_indexer_initialized)
            {
                this.lazy_initialization_indexer(indexer_key_states);
            }

            this.indexer_keys = torch.cat([this.indexer_keys, indexer_key_states], dim: 1);

            return this.indexer_keys;
        }

        public override void offload()
        {
            base.offload();

            if (this.is_indexer_initialized)
            {
                this.indexer_keys = this.indexer_keys.to("cpu", non_blocking: true);
            }
        }

        public override void prefetch()
        {
            base.prefetch();

            if (this.is_indexer_initialized && this.indexer_keys.device != this.device)
            {
                this.indexer_keys = this.indexer_keys.to(this.device, non_blocking: true);
            }
        }

        public override void reset()
        {
            base.reset();

            if (this.is_indexer_initialized)
            {
                this.indexer_keys.zero_();
            }
        }

        public override void reorder_cache(torch.Tensor beam_idx)
        {
            base.reorder_cache(beam_idx);

            if (this.is_indexer_initialized && this.indexer_keys.numel() > 0)
            {
                this.indexer_keys = this.indexer_keys.index_select(0, beam_idx.to(this.indexer_keys.device));
            }
        }

        public override void crop(long tokens_to_remove)
        {
            base.crop(tokens_to_remove);

            if (!this.is_indexer_initialized || this.indexer_keys.numel() == 0)
            {
                return;
            }

            if(tokens_to_remove > 0)
            {
                var current_length = this.indexer_keys.shape[1];

                if(tokens_to_remove >= current_length)
                {
                    return;
                }

                tokens_to_remove = current_length - tokens_to_remove;
            }

            if(tokens_to_remove == 0)
            {
                return;
            }

            this.indexer_keys = this.indexer_keys[TensorIndex.Colon, ..^(int)Math.Abs(tokens_to_remove), TensorIndex.Colon];
        }

        public override void batch_repeat_interleave(int repeats)
        {
            base.batch_repeat_interleave(repeats);

            if(this.is_indexer_initialized && this.indexer_keys.numel() > 0)
            {
                this.indexer_keys = this.indexer_keys.repeat_interleave(repeats, dim: 0);
            }
        }

        public override void batch_select_indices(torch.Tensor indices)
        {
            base.batch_select_indices(indices);

            if(this.is_indexer_initialized && this.indexer_keys.numel() > 0)
            {
                this.indexer_keys = this.indexer_keys[indices, TensorIndex.Ellipsis];
            }
        }
    }
}
