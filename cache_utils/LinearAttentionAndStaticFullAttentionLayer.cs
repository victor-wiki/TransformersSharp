using SharpUtility.Helper;
using TorchSharp;

namespace TransformersSharp.cache_utils
{
    public class LinearAttentionAndStaticFullAttentionLayer: LinearAttentionLayer
    {
        public StaticLayer staticLayer { get; private set; }

        public LinearAttentionAndStaticFullAttentionLayer(long max_cache_len, int number_of_states = 1, Dictionary<string, dynamic> kwargs = null):base(number_of_states: number_of_states, kwargs: kwargs)
        {
            this.staticLayer = new StaticLayer(max_cache_len, kwargs);
        }

        public override void lazy_initialization(torch.Tensor conv_states = null, torch.Tensor recurrent_states = null, int state_idx = 0, long? conv_kernel_size = null, List<dynamic> args = null, Dictionary<string, dynamic> kwargs = null)
        {
            args ??= new List<dynamic>();
            kwargs??= new Dictionary<string, dynamic>();

            //When the Attention cache is used with `update`, `lazy_initialization` is called with 2 positional args
            if(args.Count ==2  && kwargs.Count ==0)
            {
                this.staticLayer.lazy_initialization(args[0], args[1]);
            }

            // Otherwise, for the LinearAttention cache, when it's called in `update_conv_state` or `update_recurrent_state`, it's
            // always called with 1, 2 or 3 kwarg(s) (cause it needs to know if it's for the conv or ssm states)
            if(args.Count == 0 && ArrayHelper.GetArray(1,2,3).Contains(kwargs.Count))
            {
                this.lazy_initialization(kwargs: kwargs);
            }
        }

        public override void offload()
        {
            this.staticLayer.offload();
            base.offload();            
        }

        public override void prefetch()
        {
            this.staticLayer.prefetch();
            base.prefetch();
        }

        public override void reset()
        {
            base.reset();
            this.staticLayer.reset();
        }

        public override void reorder_cache(torch.Tensor beam_idx)
        {
            base.reorder_cache(beam_idx);
            this.staticLayer.reorder_cache(beam_idx);
        }
    }
}
