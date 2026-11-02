using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace TransformersSharp.torch_utils
{
    public class ParametrizedConv1d : Conv1d
    {
        public ModuleDict<ParametrizationList<WeightNorm>> parametrizations;

        public ParametrizedConv1d(long in_channels, long out_channels, long kernel_size, long stride = 1, long? padding = 0, Padding? padding_type = null, long dilation = 1, long groups = 1, bool bias = true, PaddingModes padding_mode = PaddingModes.Zeros, torch.Device? device = null, ScalarType? dtype = null)
         : base(in_channels, out_channels, kernel_size, stride, padding, padding_type, dilation, groups, bias, padding_mode)
        {
        }

        public Tensor get_weight()
        {
            return this.get_value("weight");
        }

        public void set_weight(dynamic value)
        {
            this.set_value("weight", value);
        }

        public Tensor get_value(string name)
        {
            if (this.parametrizations?.ContainsKey(name) == true)
            {
                var weight = this.parametrizations[name].forward();

                return weight;
            }
            else
            {
                return this.weight;
            }
        }

        public void set_value(string name, dynamic value)
        {
            if (name == "weight") ////to do
            {
                this.weight = value;
            }
            else
            {
                if (this.parametrizations is null || !this.parametrizations.ContainsKey(name))
                {
                    return;
                }

                this.parametrizations[name].right_inverse(value);
            }
        }

        /// <summary>
        /// See :meth:`~torch.nn.Module.register_load_state_dict_pre_hook` for details.
        /// 
        /// A subtle difference is that if ``with_module`` is set to ``False``, then the
        /// hook will not take the ``module`` as the first argument whereas
        /// :meth:`~torch.nn.Module.register_load_state_dict_pre_hook` always takes the
        /// ``module`` as the first argument.
        /// </summary>
        /// <param name="hook"></param>
        /// <param name="with_module"></param>
        internal dynamic _register_load_state_dict_pre_hook(Delegate hook, bool with_module = false)
        {
            return null; ////to do
        }

        public dynamic register_load_state_dict_pre_hook(Delegate hook)
        {
            return this._register_load_state_dict_pre_hook(hook, with_module: true); ////to do
        }
    }
}
