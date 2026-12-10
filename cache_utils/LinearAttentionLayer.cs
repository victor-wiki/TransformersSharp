using SharpUtility.Helper;
using System;
using System.Collections.Generic;
using System.Text;
using Tensorboard;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.tokenization;
using TransformersSharp.utils;
using static Tensorboard.CostGraphDef.Types;
using static Tensorboard.TensorShapeProto.Types;
using static TorchSharp.torch;

namespace TransformersSharp.cache_utils
{
    public class LinearAttentionLayer : LinearAttentionCacheLayerMixin
    {
        public LinearAttentionLayer(int number_of_states = 1, Dictionary<string, dynamic> kwargs = null):base(number_of_states, kwargs)
        {

        }

        public override void lazy_initialization(torch.Tensor conv_states = null, torch.Tensor recurrent_states = null, int state_idx = 0, long? conv_kernel_size = null, List<dynamic> args = null, Dictionary<string, dynamic> kwargs = null)
        {
            if (conv_states is not null)
            {
                if (this.device is null)
                {
                    this.dtype = conv_states.dtype;
                    this.device = conv_states.device;
                }

                // Even if prefill is larger/shorter than the conv_size, the tensor is usually either padded or truncated, except if
                // this.record_past is true and conv_kernel_size is provided explicitly
                conv_kernel_size = conv_kernel_size is null ? conv_states.shape.LastOrDefault() : conv_kernel_size;

                this.conv_kernel_size[state_idx] = conv_kernel_size;

                // The shape is always static, so we init as such
                this.conv_states[state_idx] = torch.zeros(EnumerableHelper.Concat(conv_states.shape.SkipLast(1), [conv_kernel_size.Value]).ToArray(), dtype: conv_states.dtype, device: conv_states.device);

                // Mark as static address to be able to use cudagraphs
                if (!import_utils.is_torchdynamo_compiling() && !this.record_past)
                {
                    //torch._dynamo.mark_static_address(this.conv_states[state_idx]); ////to do
                }

                this.is_conv_states_initialized[state_idx] = true;
            }

            if (recurrent_states is not null)
            {
                // The shape is always static, so we init as such
                this.recurrent_states[state_idx] = torch.zeros_like(recurrent_states);

                // Mark as static address to be able to use cudagraphs
                if (!import_utils.is_torchdynamo_compiling())
                {
                    //torch._dynamo.mark_static_address(this.recurrent_states[state_idx]); ////to do
                }

                this.is_recurrent_states_initialized[state_idx] = true;
            }
        }

        /// <summary>
        /// Update the linear attention cache in-place, and return the necessary conv states.
        /// </summary>
        /// <param name="conv_states"></param>
        /// <param name="state_idx"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        /// <exception cref="NotImplementedException"></exception>
        public override torch.Tensor update_conv_state(torch.Tensor conv_states = null, int state_idx = 0, long? conv_kernel_size = null, Dictionary<string, dynamic> kwargs = null)
        {
            // Lazy initialization
            if (!this.is_conv_states_initialized[state_idx])
            {
                this.lazy_initialization(conv_states: conv_states, state_idx: state_idx, conv_kernel_size: conv_kernel_size);
            }

            torch.Tensor full_conv_states = null;

            // This is prefill, simply pad the conv_states if necessary
            if (!this.has_previous_state[state_idx])
            {
                full_conv_states = conv_states;
                this.has_previous_state[state_idx] = true;

                // In this case, need to pad it to fit the conv_kernel_size
                if(!this.record_past && full_conv_states.shape.LastOrDefault() < this.conv_kernel_size[state_idx])
                {
                    var padding_length = this.conv_kernel_size[state_idx] - full_conv_states.shape.LastOrDefault();
                    padding_length = this.conv_kernel_size[state_idx] - full_conv_states.shape.LastOrDefault();
                }
            }
            // We need to return the concatenation of the current state and the full new one so that the causal conv can see the
            // correct left context - however we usually cache only the last part
            else
            {
                full_conv_states = torch.cat([this.conv_states[state_idx], conv_states], dim: -1);
            }

            // Usually, keep only the last `conv_kernel_size` tokens
            if(!this.record_past)
            {
                // Copy instead of assigning to keep the static address
                this.conv_states[state_idx].copy_(full_conv_states[TensorIndex.Ellipsis, ^(int)this.conv_kernel_size[state_idx].Value..]);
            }
            // If we need to record the past, keep the full states for now to be able to rollback later
            else
            {
                this.conv_states[state_idx] = full_conv_states;
            }

            // Return full states no matter what
            return full_conv_states;
        }

        /// <summary>
        /// Update the linear attention cache in-place, and return the necessary ssm states.
        /// </summary>
        /// <param name="recurrent_states"></param>
        /// <param name="state_idx"></param>
        /// <returns></returns>
        /// <exception cref="NotImplementedException"></exception>
        public override torch.Tensor update_recurrent_state(torch.Tensor recurrent_states, int state_idx = 0)
        {
            if(!this.is_recurrent_states_initialized[state_idx])
            {
                this.lazy_initialization(recurrent_states: recurrent_states, state_idx: state_idx);
            }

            // Note that we copy instead of assigning, to preserve the static address for cudagraphs
            this.recurrent_states[state_idx].copy_(recurrent_states);

            return this.recurrent_states[state_idx];
        }
    }
}
