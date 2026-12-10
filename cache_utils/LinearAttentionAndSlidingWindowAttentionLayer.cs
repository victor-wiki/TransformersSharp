using SharpUtility.Helper;
using System;
using System.Collections.Generic;
using System.Text;
using TorchSharp;
using static Tensorboard.ApiDef.Types;

namespace TransformersSharp.cache_utils
{
    public class LinearAttentionAndSlidingWindowAttentionLayer : LinearAttentionLayer
    {
        // The dynamic sliding attention part makes it non-compilable
        public override bool is_compileable { get; set; } = false;
        public DynamicSlidingWindowLayer dynamicSlidingWindowLayer { get; private set; }

        public LinearAttentionAndSlidingWindowAttentionLayer(int sliding_window, int number_of_states = 1, Dictionary<string, dynamic> kwargs = null)
               :base(number_of_states:number_of_states, kwargs:kwargs)
        {
            this.dynamicSlidingWindowLayer = new DynamicSlidingWindowLayer(sliding_window, kwargs);
        }

        public override void lazy_initialization(torch.Tensor conv_states = null, torch.Tensor recurrent_states = null, int state_idx = 0, long? conv_kernel_size = null, List<dynamic> args = null, Dictionary<string, dynamic> kwargs = null)
        {
            // When the Attention cache is used with `update`, `lazy_initialization` is called with 2 positional args
            if(args.Count == 2 && kwargs.Count ==0)
            {
                this.dynamicSlidingWindowLayer.lazy_initialization(args[0], args[1]);
            }

            // Otherwise, for the LinearAttention cache, when it's called in `update_conv_state` or `update_recurrent_state`, it's
            // always called with 1, 2 or 3 kwarg(s) (cause it needs to know if it's for the conv or ssm states)
            if(args.Count ==0 && ArrayHelper.GetArray(1,2,3).Contains(kwargs.Count))
            {
                this.dynamicSlidingWindowLayer.lazy_initialization(kwargs["key_states"], kwargs["value_states"]);
            }
        }

        public override void reset()
        {
            base.reset();
            this.dynamicSlidingWindowLayer.reset();
        }

        public override void reorder_cache(torch.Tensor beam_idx)
        {
            base.reorder_cache(beam_idx);
            this.dynamicSlidingWindowLayer.reorder_cache(beam_idx);
        }

        public override void crop(long tokens_to_remove)
        {
            base.crop(tokens_to_remove);
            this.dynamicSlidingWindowLayer.crop(tokens_to_remove);
        }
    }
}
