using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;
using System;
using System.Collections.Generic;
using System.Text;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.Extension;
using static Tensorboard.CostGraphDef.Types;

namespace TransformersSharp.cache_utils
{
    /// <summary>
    /// Base, abstract class for all encoder-decoder caches. Can be used to hold combinations of this-attention and
    /// cross-attention caches.
    /// </summary>
    public class EncoderDecoderCache : Cache
    {
        #region Properties
        public Dictionary<int, bool> is_updated { get; set; }
        public DynamicCache self_attention_cache { get; set; }
        public DynamicCache cross_attention_cache { get; set; }

        /// <summary>
        /// Return the batch size of the cache, or ``-1`` if no layer has been initialized yet
        /// </summary>
        public int batch_size
        {
            get
            {
                // ``LinearAttentionLayer`` sets ``batch_size`` lazily — skip layers that haven't been
                // initialized yet (``generate`` queries this on a fresh cache during cache-reuse checks).
                var values = this.layers.Where(layer => layer.hasattr("batch_size")).Select(layer => layer.batch_size).ToList();

                if (!values.HasValue())
                {
                    return -1;
                }

                if (values.ToHashSet().Count > 1)
                {
                    throw new ValueError($"The batch size is not consistent across layers: {values.ToFridenlyString()}");
                }

                return values[0];
            }
        }

        /// <summary>
        /// Return whether the cache is compilable
        /// </summary>
        public override bool is_compileable
        {
            get
            {
                return this.self_attention_cache.is_compileable;
            }
        }

        /// <summary>
        /// Return whether the cache data is initialized
        /// </summary>
        public bool is_initialized
        {
            get
            {
                var layers = this.layers.Where(layer => layer.supports_early_init).ToList();

                return layers.Count > 0 && layers.All(layer => layer.is_initialized);
            }
        }

        /// <summary>
        /// Whether `crop` can put the whole cache back as it was, so a rollback leaves no trace.
        /// </summary>
        public bool is_croppable => this.layers.All(layer => layer.is_croppable);

        /// <summary>
        /// Return whether the layers of the cache are sliding window
        /// </summary>
        public override List<bool> is_sliding => this.layers.Select(layer => (layer as object).getattr<bool>("is_sliding", false)).ToList();

        /// <summary>
        /// Return whether the layers of the cache are linear attention (Mamba/SSM) layers. Note that layers containing
        /// both linear and full attention states will return False by this function
        /// </summary>
        public override List<bool> is_linear
        {
            get
            {
                return this.layers.Select(layer => layer is LinearAttentionCacheLayerMixin && !(layer is LinearAttentionAndFullAttentionLayer)).ToList();
            }
        }

        public long max_cache_len => this.get_max_length();
        public int max_batch_size => this.batch_size;
        #endregion

        public EncoderDecoderCache(List<dynamic> caches)
        {
            // For dp and ddp support, if only one argument is passed, it should be an iterable of DynamicCache ddp data
            if (caches.Count == 1)
            {
                var self_attention_cache_data = new List<torch.Tensor>();
                var cross_attention_cache_data = new List<torch.Tensor>();

                foreach (var combined_cache_data in caches[0]) ////to do
                {
                    if (combined_cache_data.Count == 6) // two tuple of style (self_attn_k, self_attn_v, self_attn_sliding)
                    {
                        self_attention_cache_data.AddRange(combined_cache_data.Take(3));
                        cross_attention_cache_data.AddRange(combined_cache_data.Skip(3));
                    }
                    // To support old DDP-style init, we handle the case where the tuple has no sliding window tensor
                    else if (combined_cache_data.Count == 4)
                    {
                        self_attention_cache_data.AddRange(combined_cache_data.Take(2));
                        cross_attention_cache_data.AddRange(combined_cache_data.Skip(2));
                    }
                    else
                    {
                        throw new ValueError($"Expected {combined_cache_data.Count} to be 4 or 6.\n{combined_cache_data}");
                    }
                }

                this.self_attention_cache = new DynamicCache(self_attention_cache_data);
                this.cross_attention_cache = new DynamicCache(cross_attention_cache_data);
            }
            // Otherwise, we should get two arguments, a this-attention cache and a cross-attention cache
            else if (caches.Count == 2)
            {
                if (!(caches[0] is Cache) || !(caches[1] is Cache))
                {
                    throw new TypeError($"One of the two arguments is not a Cache: {caches[0].GetName()}, {caches[1].GetName()}");
                }

                this.self_attention_cache = caches[0];
                this.cross_attention_cache = caches[1];
            }
            // Error case
            else
            {
                throw new ValueError($"Expected 1 or 2 arguments, got {caches.Count}");
            }

            this.is_updated = new Dictionary<int, bool>();

            foreach (var layer_idx in RangeHelper.GetRange(this.cross_attention_cache.__len__()))
            {
                this.is_updated[layer_idx] = (bool)(this.cross_attention_cache.get_seq_length(layer_idx) > 0);
            }
        }

        public long get_max_length(int? layer_idx = null)
        {
            // For DynamicCache, where the layers are created at runtime
            if (layer_idx is not null && layer_idx >= this.layers.Count)
            {
                return -1;
            }

            if (layer_idx is null)
            {
                return this.layers.Select(layer => layer.get_max_length()).Max();
            }
            else
            {
                return this.layers[layer_idx.Value].get_max_length();
            }
        }

        /// <summary>
        /// Returns the sequence length of the cached states. A layer index can be optionally passed.
        /// </summary>
        /// <param name="layer_idx"></param>
        /// <returns></returns>
        public override long get_seq_length(int layer_idx = 0)
        {
            return this.self_attention_cache.get_seq_length(layer_idx);
        }

        public override void activate_past_recording()
        {
            this.self_attention_cache.activate_past_recording();
        }

        /// <summary>
        /// Reorders the cache for beam search, given the selected beam indices.
        /// </summary>
        /// <param name="beam_idx"></param>
        public override void reorder_cache(torch.Tensor beam_idx)
        {
            this.self_attention_cache.reorder_cache(beam_idx);
            this.cross_attention_cache.reorder_cache(beam_idx);
        }
    }
}
