using TorchSharp;
using TransformersSharp.utils;
using static TorchSharp.torch;

namespace TransformersSharp.cache_utils
{
    /// <summary>
    /// A static cache layer that stores the key and value states as static tensors of shape `[batch_size, num_heads, max_cache_len), head_dim]`.
    /// It lazily allocates its full backing tensors, and then mutates them in-place. Built for `torch.compile` support.
    /// </summary>
    public class StaticLayer : CacheLayerMixin
    {
        public bool is_compileable { get; set; } = true;
        public bool is_sliding { get; set; }
        public long max_cache_len { get; set; }
        public long batch_size { get; set; }
        public long num_heads { get; set; }
        public long v_head_dim { get; set; }
        public long k_head_dim { get; set; }

        public StaticLayer(long max_cache_len, Dictionary<string, dynamic> kwargs = null) : base(kwargs)
        {
            this.max_cache_len = max_cache_len;

            // Very important that it's a tensor here, to avoid recompiling when we update it and use it to create positions
            this.cumulative_length = torch.tensor(0, dtype: torch.int32);
        }

        public override void lazy_initialization(torch.Tensor key_states, torch.Tensor value_states)
        {
            (this.dtype, this.device) = (key_states.dtype, key_states.device);
            (this.batch_size, this.num_heads) = (key_states.shape[0], key_states.shape[1]);
            this.v_head_dim = value_states.shape.LastOrDefault();
            this.k_head_dim = key_states.shape.LastOrDefault();

            this.keys = torch.zeros([this.batch_size, this.num_heads, this.max_cache_len, this.k_head_dim],
                           dtype: this.dtype,
                           device: this.device
                       );

            this.values = torch.zeros([this.batch_size, this.num_heads, this.max_cache_len, this.v_head_dim],
                            dtype: this.dtype,
                            device: this.device
                        );

            this.cumulative_length = this.cumulative_length.to(this.device);

            // Note: `mark_static_address` is used to tag the tensors as a fixed data pointer, preventing compiled graph
            // breaks or cudagraph skips due to inplace mutations when updating the cache. However, it is not supported when
            // tracing the graph, so we skip it in this case. As prefill should never be compiled, this is not an issue and it
            // will still be run (except when users compile prefill explicitly, but this should be avoided!)
            // Without this, we cannot use cudagraphs!!
            if (!import_utils.is_torchdynamo_compiling()) ////to do
            {
                //torch._dynamo.mark_static_address(this.keys);
                //torch._dynamo.mark_static_address(this.values);
                //torch._dynamo.mark_static_address(this.cumulative_length);
            }

            this.is_initialized = true;
        }

        public override (torch.Tensor, torch.Tensor) update(torch.Tensor key_states, torch.Tensor value_states, List<dynamic> args = null, Dictionary<string, dynamic> kwargs = null)
        {
            // Lazy initialization
            if(!is_initialized)
            {
                this.lazy_initialization(key_states, value_states);
            }

            // Create a tensor to slice the static kv at the correct indices
            var kv_length = key_states.shape.TakeLast(2).FirstOrDefault();
            var cache_position = torch.arange(kv_length, device: this.device) + this.cumulative_length;

            // Note that has to be performed in-place, as we have a static address that we need to keep
            this.cumulative_length.add_(kv_length);

            // Update the cache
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

            return (this.keys, this.values);
        }

        public override (long, long) get_mask_sizes(long query_length)
        {
            var kv_offset = 0;
            var kv_length = this.max_cache_len;

            return (kv_length, kv_offset);
        }

        public override long get_seq_length()
        {
            return this.is_initialized ? this.cumulative_length : 0;
        }

        public override long get_max_length()
        {
            return this.max_cache_len;
        }
    }
}
