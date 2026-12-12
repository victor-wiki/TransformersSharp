using SharpUtility.Helper;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.Extension;
using static TorchSharp.torch;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.cache_utils
{
    /// <summary>
    /// A `Cache` is mostly a list of `CacheLayerMixin` objects, one per model layer. It serves as a container for
    /// the Cache of each layer.
    /// </summary>
    public class Cache
    {
        public List<dynamic> layers { get; set; } = new List<dynamic>();
        public Type layer_class_to_replicate { get; set; }
        public bool offloading { get; set; }
        public bool only_non_sliding { get; set; }
        public dynamic prefetch_stream { get; set; }

        /// <summary>
        /// Return whether the layers of the cache are linear attention (Mamba/SSM) layers. Note that layers containing
        /// both linear and full attention states will return False by this function
        /// </summary>       
        public virtual List<bool> is_linear
        {
            get
            {
                return this.layers.Select(layer => layer is LinearAttentionCacheLayerMixin && !(layer is LinearAttentionAndFullAttentionLayer)).ToList();
            }
        }

        /// <summary>
        /// Return whether the layers of the cache are sliding window
        /// </summary>
        public virtual List<bool> is_sliding
        {
            get
            {
                return this.layers.Select(layer => (layer as object).getattr<bool>("is_sliding", false)).ToList();
            }
        }

        /// <summary>
        /// Return whether the cache is compilable
        /// </summary>
        public virtual bool is_compileable
        {
            get
            {
                // For DynamicCache dispatching the layers lazily (otherwise, all([]) is True)
                if (this.layers.Count == 0)
                {
                    return false;
                }

                return this.layers.All(layer => layer.is_compileable);
            }
        }

        public Cache() { }

        public Cache(List<dynamic> layers = null, Type layer_class_to_replicate = null, bool offloading = false, bool offload_only_non_sliding = true)
        {
            this.Init(layers, layer_class_to_replicate, offloading, offload_only_non_sliding);
        }

        public void Init(List<dynamic> layers = null, Type layer_class_to_replicate = null, bool offloading = false, bool offload_only_non_sliding = true)
        {
            if (layers is not null && layer_class_to_replicate is not null)
            {
                throw new ValueError("You can construct a Cache either from a list `layers` of all the predefined `CacheLayer`, or from a " +
                    "`layer_class_to_replicate`, in which case the Cache will append a new layer corresponding to " +
                    "`layer_class_to_replicate` for each new call to `update` with an idx not already in the Cache.");
            }

            if (layers is null && layer_class_to_replicate is null)
            {
                throw new ValueError("You should provide exactly one of `layers` or `layer_class_to_replicate` to initialize a Cache.");
            }

            this.layers = layers is not null ? layers : [];
            this.layer_class_to_replicate = layer_class_to_replicate;
            this.offloading = offloading;

            if (offloading)
            {
                this.only_non_sliding = offload_only_non_sliding;
                // this.prefetch_stream = torch.Stream(); ////to do
            }
        }

        /// <summary>
        /// Prefetch the next offloaded layer on its device, starting at `layer_idx` and circling back to the beginning
        /// if needed. Linear-attention layers are never offloaded and are skipped, as are sliding layers when
        /// `only_non_sliding`. Note that we use a non-default stream for this, to avoid blocking.
        /// </summary>
        /// <param name="layer_idx"></param>
        /// <param name="only_non_sliding"></param>
        public void prefetch(int layer_idx, bool only_non_sliding = true)
        {
            // Whether each layer is offloaded, hence worth prefetching: linear-attention layers never go through the
            // offloading `update` path, and sliding layers are skipped when `only_non_sliding` (kept resident).
            var is_offloaded = this.is_linear.Zip(this.is_sliding, (is_linear, is_sliding) => !is_linear && !(only_non_sliding && is_sliding)).ToList();

            try
            {
                // Try to find the next offloaded layer, starting at `layer_idx`
                layer_idx = layer_idx + is_offloaded.Skip(layer_idx).ToList().IndexOf(true);
            }
            catch (Exception ex)
            {
                layer_idx = is_offloaded.IndexOf(true);
            }

            this.layers[layer_idx].prefetch();
        }

        /// <summary>
        /// Offload a given `layer_idx`. If `only_non_sliding` is True, it will offload `layer_idx` only if it is a
        /// non-sliding layer. Note that we do it on the default stream, so that we ensure all earlier
        /// computation in the layer's `update` methods are finished.
        /// </summary>
        /// <param name="layer_idx"></param>
        /// <param name="only_non_sliding"></param>
        public void offload(int layer_idx, bool only_non_sliding = true)
        {
            if (!(only_non_sliding && this.is_sliding[layer_idx]))
            {
                this.layers[layer_idx].offload();
            }
        }

        /// <summary>
        /// Updates the cache with the new `key_states` and `value_states` for the layer `layer_idx`.
        /// </summary>
        /// <param name="key_states"></param>
        /// <param name="value_states"></param>
        /// <param name="layer_idx"></param>
        /// <param name="args"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public (torch.Tensor, torch.Tensor) update(torch.Tensor key_states, torch.Tensor value_states, int layer_idx, List<dynamic> args = null, Dictionary<string, dynamic> kwargs = null)
        {
            // In this case, the `layers` were not provided, and we must append as much as `layer_idx`
            if (this.layer_class_to_replicate is not null)
            {
                while (this.layers.Count <= layer_idx)
                {
                    var instance = Activator.CreateInstance(this.layer_class_to_replicate);

                    this.layers.Add(instance);
                }
            }

            if (this.offloading)
            {
                // Wait for the stream to finish if needed, and start prefetching the next layer
                //torch.cuda.default_stream(key_states.device).wait_stream(this.prefetch_stream); ////to do
                this.prefetch(layer_idx + 1, this.only_non_sliding);
            }

            var result = this.layers[layer_idx].update(key_states, value_states, args: args, kwargs: kwargs);

            var keys = result.Item1;
            var values = result.Item2;

            if (this.offloading)
            {
                this.offload(layer_idx, this.only_non_sliding);
            }

            return (keys, values);
        }

        /// <summary>
        /// Updates the cache with the new `conv_states` for the layer `layer_idx`.
        /// </summary>
        /// <param name="conv_states"></param>
        /// <param name="layer_idx"></param>
        /// <param name="state_idx"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public torch.Tensor update_conv_state(torch.Tensor conv_states, int layer_idx, int state_idx = 0, Dictionary<string, dynamic> kwargs = null)
        {
            // NOTE: if we slightly break `update` arg order, we could combine this with it, and allow offloading support
            // out of the box
            if (!(this.layers[layer_idx] is LinearAttentionCacheLayerMixin))
            {
                throw new ValueError("Cannot call `update_conv_state` on a non-LinearAttention layer!");
            }

            conv_states = this.layers[layer_idx].update_conv_state(conv_states, state_idx, kwargs: kwargs);

            return conv_states;
        }

        /// <summary>
        /// Returns the sequence length of the cache for the given layer.
        /// </summary>
        /// <param name="layer_idx"></param>
        /// <returns></returns>
        public virtual long get_seq_length(int layer_idx = 0)
        {
            if (layer_idx >= this.layers.Count)
            {
                return 0;
            }

            // For alternating attention/linear attention  caches, `get_seq_length` needs to use attention layer idx when called with default layer_idx
            if (!(this.layers[layer_idx] is CacheLayerMixin))
            {
                // If this is called with non-default arg, raise
                if (layer_idx != 0)
                {
                    throw new ValueError($"You called `get_seq_length` on layer index {layer_idx}, but this layer is a LinearAttention layer, which " +
                        "does not track sequence length.");
                }

                try
                {
                    // Use the first attention layer
                    layer_idx = RangeHelper.GetRange(this.__len__()).Where(idx => this.layers[idx] is CacheLayerMixin).FirstOrDefault();
                }
                catch (Exception)
                {
                    throw new ValueError("`get_seq_length` can only be called on Attention layers, and the current Cache seem to only contain " +
                        "LinearAttention layers.");
                }
            }

            return this.layers[layer_idx].get_seq_length();
        }

        public int __len__()
        {
            return this.layers.Count;
        }

        /// <summary>
        /// Returns the current offset of the query for the given `layer_idx`. It's always equal to the cache length, i.e.
        /// `get_seq_length(layer_idx)`, except for MTP layers.
        /// </summary>
        /// <param name="layer_idx"></param>
        /// <returns></returns>
        public long get_query_offset(int layer_idx = 0)
        {
            // It's simply equal to the length of the past states, except in very specific cases, see `MtpCache`
            return this.get_seq_length(layer_idx: layer_idx);
        }

        /// <summary>
        /// Return a tuple (kv_length, kv_offset) corresponding to the length and offset that will be returned for
        /// the given layer at `layer_idx`.
        /// The masks are then prepared according to the given lengths (kv_length, kv_offset) and patterns for each layer.
        /// </summary>
        /// <param name="query_length"></param>
        /// <param name="layer_idx"></param>
        /// <returns></returns>
        public (long, int) get_mask_sizes(long query_length, int layer_idx)
        {
            // For DynamicCache, where the layers are created at runtime -> if it was not yet created, the size is
            // simply the query_length
            if (layer_idx >= this.layers.Count)
            {
                return (query_length, 0);
            }

            // For alternating attention/linear attention caches, `get_mask_sizes` needs to use attention layer idx when called with default layer_idx
            if (!(this.layers[layer_idx] is CacheLayerMixin))
            {
                // If this is called with non-default arg, raise
                if (layer_idx != 0)
                {
                    throw new ValueError($"You called `get_mask_sizes` on layer index {layer_idx}, but this layer is a LinearAttention layer, which " +
                        "does not track sequence length.");
                }

                try
                {
                    // Use the first attention layer
                    layer_idx = RangeHelper.GetRange(this.__len__()).Where(idx => this.layers[idx] is CacheLayerMixin).FirstOrDefault();
                }
                catch (Exception ex)
                {
                    throw new ValueError("`get_mask_sizes` can only be called on Attention layers, and the current Cache seem to only contain " +
                        "LinearAttention layers.");
                }
            }

            return this.layers[layer_idx].get_mask_sizes(query_length);
        }

        /// <summary>
        /// Initialize all the layers in advance (it's otherwise lazily initialized on the first `update` call).
        /// This is useful for our `export` recipes, as `export` needs everything in advance.
        /// </summary>
        /// <param name="batch_size"></param>
        /// <param name="num_heads"></param>
        /// <param name="head_dim"></param>
        /// <param name="dtype"></param>
        /// <param name="device"></param>
        public void early_initialization(long batch_size, dynamic num_heads, dynamic head_dim, ScalarType dtype, Device device)
        {
            // To allow different num_heads and head_dim depending on layers, we accept lists
            if (num_heads is int)
            {
                num_heads = Enumerable.Repeat(num_heads, this.__len__()).ToList();
            }

            if (head_dim is int)
            {
                head_dim = Enumerable.Repeat(head_dim, this.__len__()).ToList();
            }

            if (num_heads.Count != this.layers.Count)
            {
                throw new ValueError($"`num_head` was provided as a list of length {num_heads.Count}, but the Cache currently has {this.layers.Count} layers");
            }

            if (head_dim.Count != this.layers.Count)
            {
                throw new ValueError($"`head_dim` was provided as a list of length {num_heads.Count}, but the Cache currently has {this.layers.Count} layers");
            }

            for (var i = 0; i < this.layers.Count; i++)
            {
                var layer = this.layers[i];
                var layer_num_heads = num_heads[i];
                var layer_head_dim = head_dim[i];

                if (!layer.supports_early_init || layer.is_initialized)
                {
                    continue;
                }

                // Note that the initialization needs all dimensions (except -2), as well as device and dtype, so we use
                // this fake tensor approach. It has size 0 on the -2 dimension, so it does not allocate any data (it only
                // creates an empty tensor with correct shape, dtype and device), which is very efficient and practical
                var fake_kv_tensor = torch.zeros([batch_size, layer_num_heads, 0, layer_head_dim], dtype: dtype, device: device);

                // Init the layer
                layer.lazy_initialization(fake_kv_tensor, fake_kv_tensor);
            }
        }

        /// <summary>
        /// Calling this function will activate past state recording, meaning that cache with fixed size such as a linear cache will
        /// wait for a call to `crop` before restricting the size of its cached states, in order to be able to retrieve previous full states.
        /// </summary>
        public virtual void activate_past_recording()
        {
            foreach (var layer_idx in RangeHelper.GetRange(this.layers.Count))
            {
                if (this.layers[layer_idx].hasattr("activate_past_recording"))
                {
                    this.layers[layer_idx].activate_past_recording();
                }
            }
        }

        /// <summary>
        /// Reorder the cache for beam search
        /// </summary>
        public virtual void reorder_cache(torch.Tensor beam_idx)
        {
            foreach(var layer_idx in RangeHelper.GetRange(this.layers.Count))
            {
                this.layers[layer_idx].reorder_cache(beam_idx);
            }    
        }
    }
}
