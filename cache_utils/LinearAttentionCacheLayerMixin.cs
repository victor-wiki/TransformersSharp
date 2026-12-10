using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;
using System;
using System.Collections.Generic;
using System.Text;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.tokenization;
using static Tensorboard.CostGraphDef.Types;
using static TorchSharp.torch;

namespace TransformersSharp.cache_utils
{
    /// <summary>
    /// Base, abstract class for a linear attention single layer's cache.
    /// </summary>
    public abstract class LinearAttentionCacheLayerMixin
    {
        // All shapes are static by essence in a LinearAttention layer, so it is compilable
        public virtual bool is_compileable { get; set; } = true;

        // Linear attention layers track their own conv/recurrent states; they don't use the key/value early-init path.
        public bool supports_early_init { get; set; }

        public int number_of_states { get; set; }

        public Dictionary<int, torch.Tensor> conv_states { get; set; } = new Dictionary<int, torch.Tensor>();
        public Dictionary<int, torch.Tensor> recurrent_states { get; set; } = new Dictionary<int, torch.Tensor>();
        public Dictionary<int, bool> is_conv_states_initialized { get; set; } = new Dictionary<int, bool>();
        public Dictionary<int, bool> is_recurrent_states_initialized { get; set; } = new Dictionary<int, bool>();
        public Dictionary<int, bool> has_previous_state { get; set; } = new Dictionary<int, bool>();
        public Dictionary<int, long?> conv_kernel_size { get; set; } = new Dictionary<int, long?>();
        public torch.Device? device { get; set; }
        public ScalarType? dtype { get; set; }
        public bool record_past { get; set; }

        public LinearAttentionCacheLayerMixin(int number_of_states = 1, Dictionary<string, dynamic> kwargs = null)
        {
            this.number_of_states = number_of_states;


            // We allow to have an arbitrary number of cached states inside a single layer
            foreach (var i in RangeHelper.GetRange(number_of_states))
            {
                this.conv_states[i] = null;
                this.recurrent_states[i] = null;
                this.is_conv_states_initialized[i] = false;
                this.is_recurrent_states_initialized[i] = false;
                this.has_previous_state[i] = false;
                this.conv_kernel_size[i] = null;
            }

            this.device = null;
            this.dtype = null;
        }

        public abstract void lazy_initialization(torch.Tensor conv_states = null, torch.Tensor recurrent_states = null, int state_idx = 0, long? conv_kernel_size = null, List<dynamic> args = null, Dictionary<string, dynamic> kwargs = null);

        public abstract torch.Tensor update_conv_state(torch.Tensor conv_states = null, int state_idx = 0, long? conv_kernel_size = null, Dictionary<string, dynamic> kwargs = null);

        public abstract torch.Tensor update_recurrent_state(torch.Tensor recurrent_states, int state_idx = 0);

        /// <summary>
        /// Whether `crop` can put this layer back as it was. This is only supported when there are no recurrent states.
        /// </summary>
        public bool is_croppable
        {
            get
            {
                if (this.is_recurrent_states_initialized.Values.Any(item => item))
                {
                    return false;
                }

                // If nothing is initialized, return False as we don't yet know whether we will have any recurrent states or no, so let's be
                // extra careful. If a conv states is initialized but no recurrent states are, then we return True as we know that we will never
                // have any recurrent state (they are updated in the same forward)

                return this.is_conv_states_initialized.Values.Any(item => item);
            }
        }

        /// <summary>
        /// Offload this layer's data to CPU device.
        /// </summary>
        public virtual void offload()
        {
            foreach (var i in RangeHelper.GetRange(this.number_of_states))
            {
                if (this.is_conv_states_initialized[i] && this.conv_states[i].device != this.device)
                {
                    this.conv_states[i] = this.conv_states[i].to(this.device, non_blocking: true);
                }

                if (this.is_recurrent_states_initialized[i] && this.recurrent_states[i].device != this.device)
                {
                    this.recurrent_states[i] = this.recurrent_states[i].to(this.device, non_blocking: true);
                }
            }
        }

        /// <summary>
        /// Resets the cache values while preserving the objects
        /// </summary>
        public virtual void reset()
        {
            foreach (var i in RangeHelper.GetRange(this.number_of_states))
            {
                if (this.is_conv_states_initialized[i])
                {
                    this.conv_states[i].zero_();
                }

                if (this.is_recurrent_states_initialized[i])
                {
                    this.recurrent_states[i].zero_();
                }

                this.has_previous_state[i] = false;
            }
        }

        /// <summary>
        /// n case of layer offloading, this allows to move the data back to the layer's device ahead of time.
        /// </summary>
        public virtual void prefetch()
        {
            foreach (var i in RangeHelper.GetRange(this.number_of_states))
            {
                if (this.is_conv_states_initialized[i] && this.conv_states[i].device != this.device)
                {
                    this.conv_states[i] = this.conv_states[i].to(this.device, non_blocking: true);
                }

                if (this.is_recurrent_states_initialized[i] && this.recurrent_states[i].device != this.device)
                {
                    this.recurrent_states[i] = this.recurrent_states[i].to(this.device, non_blocking: true);
                }
            }
        }

        /// <summary>
        /// Reorders the cache for beam search, given the selected beam indices.
        /// </summary>
        /// <param name="beam_idx"></param>
        public virtual void reorder_cache(torch.Tensor beam_idx)
        {
            foreach (var i in RangeHelper.GetRange(this.number_of_states))
            {
                if (this.is_conv_states_initialized[i])
                {
                    this.conv_states[i] = this.conv_states[i].index_select(0, beam_idx.to(this.device));
                }

                // recurrent_states can stay empty sometimes, see e.g. lfm2 which only uses the conv_states
                if (this.is_recurrent_states_initialized[i])
                {
                    this.recurrent_states[i] = this.recurrent_states[i].index_select(0, beam_idx.to(this.device));
                }
            }
        }

        /// <summary>
        /// Calling this function will activate past state recording, meaning that a call to `update_conv_states` will
        /// wait for a call to `crop` before restricting the size of the `conv_states` to `conv_kernel_size`, to be able
        /// to retrieve previous full states.
        /// </summary>
        public void activate_past_recording()
        {
            this.record_past = true;
        }

        /// <summary>
        /// Remove `tokens_to_remove` tokens from the current cache layer. This will also restrict the size of the cached states back to their
        /// minimal working size, i.e. `conv_kernel_size`. This means that `crop(0)` will not necessarily always be a no-op, as it may
        /// still remove useless states (i.e. states that are not needed for the next `forward`).
        /// </summary>
        /// <param name="tokens_to_remove"></param>
        public virtual void crop(long tokens_to_remove)
        {
            if (!this.record_past)
            {
                throw new RuntimeError("`crop` was called, but the current layer does not track past states. Call `activate_past_recording` before " +
                     "`crop` to be able to rollback the cache.");
            }

            if (tokens_to_remove > 0)
            {
                throw new RuntimeError("Linear attention layers can only be cropped by passing a negative int, to specify how many tokens to remove");
            }

            foreach (var i in RangeHelper.GetRange(this.number_of_states))
            {
                tokens_to_remove = Math.Abs(tokens_to_remove);

                // In this case, simply restrict the size back to `conv_kernel_size` without cropping
                if (tokens_to_remove == 0)
                {
                    this.conv_states[i] = this.conv_states[i][TensorIndex.Ellipsis, ^(int)this.conv_kernel_size[i].Value..];
                }
                // This both crop the last `tokens_to_remove`, as well as resize the conv states to `conv_kernel_size` as we never
                // need more for the next forward
                else
                {
                    this.conv_states[i] = this.conv_states[i][TensorIndex.Ellipsis, ^(int)(tokens_to_remove + this.conv_kernel_size[i].Value)..^(int)tokens_to_remove];
                }
            }
        }

        public long get_max_length()
        {
            // LinearAttention layer have no sequence length dimension, so simply return -1 here
            return -1;
        }
    }
}
