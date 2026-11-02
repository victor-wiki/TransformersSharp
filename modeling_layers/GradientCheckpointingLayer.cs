using SharpUtility.Extension;
using SharpUtility.Helper;
using static TorchSharp.torch;

namespace TransformersSharp.modeling_layers
{
    /// <summary>
    /// Base class for layers with gradient checkpointing.
    /// 
    /// This class enables gradient checkpointing functionality for a layer. By default, gradient checkpointing is disabled
    /// (`gradient_checkpointing = False`). When `model.set_gradient_checkpointing()` is called, gradient checkpointing is
    /// enabled by setting `gradient_checkpointing = True` and assigning a checkpointing function to `_gradient_checkpointing_func`.
    /// </summary>
    public class GradientCheckpointingLayer : nn.Module
    {
        // Layers that only read the KV cache can set this to keep it under gradient checkpointing (the recompute reads the
        // same states). Writers must leave it `False`, otherwise the cache is updated a second time on the backward replay.
        private bool _can_checkpoint_with_cache = false;

        public bool gradient_checkpointing { get; set; }


        public GradientCheckpointingLayer() : base(nameof(GradientCheckpointingLayer))
        {

        }

        public dynamic call(Tensor input, Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            if (this.gradient_checkpointing && this.training)
            {
                var do_warn = false;
                var layer_name = this.GetType().Name;
                var message = $"Caching is incompatible with gradient checkpointing in {layer_name}. Setting";

                if (kwargs.get<bool>("use_cache", false))
                {
                    kwargs["use_cache"] = false;
                    message += " `use_cache=False`,";
                    do_warn = true;
                }

                if (!this._can_checkpoint_with_cache)
                {
                    // different names for the same thing in different layers
                    if (kwargs.get<dynamic>("past_key_values", null) is not null)
                    {
                        kwargs["past_key_values"] = null;
                        message += " `past_key_values=None`,";
                        do_warn = true;
                    }

                    if (kwargs.get<dynamic>("layer_past", null) is not null)
                    {
                        kwargs["layer_past"] = null;
                        message += " `layer_past=None`,";
                        do_warn = true;
                    }


                }

                // warn if anything was changed
                if (do_warn)
                {
                    message = message.TrimEnd(',') + ".";
                    LogHelper.LogWarnning(message);
                }

                //return this._gradient_checkpointing_func(partial(super().__call__, **kwargs), *args); ////to do
            }

            return null; ////to do
        }

        public virtual Tensor forward(Tensor input)
        {
            return input;
        }
    }
}
