using SharpUtility.Helper;
using System;
using System.Collections.Generic;
using System.Text;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.Extension;
using TransformersSharp.tokenization;
using static Tensorboard.CostGraphDef.Types;
using static TorchSharp.torch;

namespace TransformersSharp.cache_utils
{
    /// <summary>
    /// Base, abstract class for a single layer's cache.
    /// </summary>
    public abstract class CacheLayerMixin
    {
        // Subclasses can set `_layer_type` to auto-register themselves in the mappings, if the class definition lives in a modeling
        // file instead of this file. This allows to update the mapping only when the modeling file is imported, which simplifies imports
        private string _layer_type = null;

        public bool is_compileable { get; set; }
        public virtual bool is_croppable { get; set; }
        public bool supports_early_init { get; set; } = true;

        public torch.Tensor keys { get; set; }
        public torch.Tensor values { get; set; }
        public bool is_initialized { get; set; }
        public torch.Device? device { get; set; }
        public ScalarType? dtype { get; set; }
        public dynamic cumulative_length { get; set; }

        public CacheLayerMixin(Dictionary<string, dynamic> kwargs = null)
        {

        }

        public abstract void lazy_initialization(torch.Tensor key_states, torch.Tensor value_states);

        public abstract (torch.Tensor, torch.Tensor) update(torch.Tensor key_states, torch.Tensor value_states, List<dynamic> args = null, Dictionary<string, dynamic> kwargs = null);

        public abstract (long, long) get_mask_sizes(long query_length);

        public abstract long get_seq_length();
        public abstract long get_max_length();

        /// <summary>
        /// Offload this layer's data to CPU device.
        /// </summary>
        public virtual void offload()
        {
            if (this.is_initialized)
            {
                this.keys = this.keys.to("cpu", non_blocking: true);
                this.values = this.values.to("cpu", non_blocking: true);
            }
        }

        /// <summary>
        /// In case of layer offloading, this allows to move the data back to the layer's device ahead of time.
        /// </summary>
        public virtual void prefetch()
        {
            if (this.is_initialized && this.keys.device != this.device)
            {
                this.keys = this.keys.to(this.device, non_blocking: true);
                this.values = this.values.to(this.device, non_blocking: true);
            }
        }

        /// <summary>
        /// Resets the cache values while preserving the objects
        /// </summary>
        public virtual void reset()
        {
            if(this.is_initialized)
            {
                this.keys.zero_();
                this.values.zero_();
            }

            // This attribute is set on several Layers
            if(this.hasattr("cumulative_length"))
            {
                // It can either be an int for dynamic layers, or a tensor for static layers
                if(cumulative_length is int)
                {
                    this.cumulative_length = 0;
                }
                else
                {
                    this.cumulative_length.zero_();
                }
            }
        }

        /// <summary>
        /// Reorders this layer's cache for beam search.
        /// </summary>
        /// <param name="beam_idx"></param>
        public virtual void reorder_cache(torch.Tensor beam_idx)
        {
            if(this.get_seq_length() > 0)
            {
                this.keys = this.keys.index_select(0, beam_idx.to(this.keys.device));
                this.values = this.values.index_select(0, beam_idx.to(this.values.device));
            }
        }

        public long get_max_cache_shape()
        {
            LogHelper.LogWarnning("`get_max_cache_shape` is deprecated, and will be removed in version 5.16. Please use `get_max_length` instead");

            return this.get_max_length();
        }
    }
}
