using SharpUtility.Extension;
using SharpUtility.Helper;
using System;
using System.Collections.Generic;
using System.Text;
using TorchSharp;
using TorchSharp.Modules;

namespace TransformersSharp.cache_utils
{
    public class LinearAttentionAndFullAttentionLayer : LinearAttentionLayer
    {
        // The dynamic Attention part makes it non-compilable
        public bool is_compileable { get; set; }

        public DynamicLayer dynamicLayer { get; private set; }

        public LinearAttentionAndFullAttentionLayer(int number_of_states = 1, Dictionary<string, dynamic> kwargs = null) : base(number_of_states, kwargs)
        {
            this.dynamicLayer = new DynamicLayer(kwargs);
        }

        public void lazy_initialization(List<dynamic> args, Dictionary<string, dynamic> kwargs)
        {
            // When the Attention cache is used with `update`, `lazy_initialization` is called with 2 positional args
            if(args.Count == 2 && kwargs.Count == 0)
            {
                dynamicLayer.lazy_initialization(args[0], args[1]);
            }

            // Otherwise, for the LinearAttention cache, when it's called in `update_conv_state` or `update_recurrent_state`, it's
            // always called with 1, 2 or 3 kwarg(s) (cause it needs to know if it's for the conv or ssm states)
            if(args.Count ==0 && ArrayHelper.GetArray(1,2,3).Contains(kwargs.Count))
            {
                this.lazy_initialization(conv_states: kwargs["conv_states"], recurrent_states: kwargs["conv_states"], state_idx: kwargs.get("state_idx",0), conv_kernel_size: kwargs.GetValueOrDefault("conv_kernel_size"));
            }
        }

        public override void offload()
        {
            this.dynamicLayer.offload();
            base.offload();
        }

        public override void prefetch()
        {
            this.dynamicLayer.prefetch();
            base.prefetch();
        }

        public override void reset()
        {
            base.reset();
            this.dynamicLayer.reset();
        }

        public override void reorder_cache(torch.Tensor beam_idx)
        {
            base.reorder_cache(beam_idx);
            this.dynamicLayer.reorder_cache(beam_idx);
        }

        public override void crop(long tokens_to_remove)
        {
            base.crop(tokens_to_remove);
            this.dynamicLayer.crop(tokens_to_remove);
        }
    }
}
