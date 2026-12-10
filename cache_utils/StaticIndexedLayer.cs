using TorchSharp;
using TransformersSharp.utils;
using static TorchSharp.torch;

namespace TransformersSharp.cache_utils
{
    /// <summary>
    /// A `StaticLayer` with an additional statically-allocated indexer key cache for Dynamic Sparse
    /// Attention(DSA) models(e.g.GLM MoE DSA, DeepSeek V32). This is the static, `torch.compile`-friendly
    /// counterpart of `DynamicIndexedLayer`: the indexer key buffer is preallocated once and mutated in-place.
    /// 
    /// The main K / V cache is inherited from `StaticLayer` (`[batch_size, num_heads, max_cache_len, head_dim]`).
    /// The indexer key cache stores a tensor of shape `[batch_size, max_cache_len, index_head_dim]` (3D, single-head).
    /// </summary>
    public class StaticIndexedLayer : StaticLayer
    {
        public torch.Tensor indexer_keys { get; set; }
        public bool is_indexer_initialized { get; set; }
        public torch.Tensor indexer_cumulative_length { get; set; }
        public ScalarType indexer_dtype { get; set; }
        public Device indexer_device { get; set; }

        public StaticIndexedLayer(long max_cache_len, Dictionary<string, dynamic> kwargs = null) : base(max_cache_len, kwargs)
        {
            // The indexer update runs independently of (and after) the main K/V `update` in the attention
            // forward, so it tracks its own cumulative length rather than reusing `this.cumulative_length`.
            this.indexer_cumulative_length = torch.tensor(0, dtype: torch.int32);
        }

        public void lazy_initialization_indexer(Tensor indexer_key_states)
        {
            (this.indexer_dtype, this.indexer_device) = (indexer_key_states.dtype, indexer_key_states.device);
            var (batch_size, _, index_head_dim) = (indexer_key_states.shape[0], indexer_key_states.shape[1], indexer_key_states.shape[2]);

            this.indexer_keys = torch.zeros(
                [batch_size, this.max_cache_len, index_head_dim],
                dtype : this.indexer_dtype,
                device : this.indexer_device
            );

            this.indexer_cumulative_length = this.indexer_cumulative_length.to(this.indexer_device);

            // Tag as static addresses for cudagraphs / compile, mirroring the main K/V buffers.
            if(!import_utils.is_torchdynamo_compiling()) ////to do
            {
                //torch._dynamo.mark_static_address(this.indexer_keys);
                //torch._dynamo.mark_static_address(this.indexer_cumulative_length);
            }

            this.is_indexer_initialized = true;
        }

        /// <summary>
        /// Update the indexer key cache in-place at the current positions, and return the full static buffer.
        /// </summary>
        /// <param name="indexer_key_states">New indexer keys, shape `[batch_size, seq_len, index_head_dim]`.</param>
        /// <returns></returns>
        public torch.Tensor update_indexer(torch.Tensor indexer_key_states)
        {
            if(!this.is_indexer_initialized)
            {
                this.lazy_initialization_indexer(indexer_key_states);
            }

            var seq_len = indexer_key_states.shape[1];
            var cache_position = torch.arange(seq_len, device : this.indexer_device) + this.indexer_cumulative_length;

            // In-place to preserve the static data pointer (required for cudagraphs).
            this.indexer_cumulative_length.add_(seq_len);

            try
            {
                this.indexer_keys.index_copy_(1, cache_position, indexer_key_states);
            }
            catch (Exception ex)
            {
                // Fallback for devices like MPS where index_copy_ might not be supported.
                this.indexer_keys[TensorIndex.Colon, cache_position] = indexer_key_states;
            }

            return this.indexer_keys;
        }

        public override void reset()
        {
            base.reset();

            if(this.is_indexer_initialized)
            {
                this.indexer_keys.zero_();
                this.indexer_cumulative_length.zero_();
            }
        }

        public override void reorder_cache(Tensor beam_idx)
        {
            base.reorder_cache(beam_idx);

            if(this.is_indexer_initialized && this.indexer_keys.numel() > 0)
            {
                this.indexer_keys = this.indexer_keys.index_select(0, beam_idx.to(this.indexer_keys.device));
            }
        }
    }
}
