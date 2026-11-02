using SharpUtility.Extension;
using static TorchSharp.torch;

namespace TransformersSharp.torch_utils
{
    public class parametrizations
    {
        /// <summary>
        /// Apply weight normalization to a parameter in the given module.
        /// </summary>
        /// <param name="module"></param>
        /// <param name="name"></param>
        /// <param name="dim"></param>
        /// <returns></returns>
        public static ParametrizedConv1d weight_norm(ParametrizedConv1d module, string name = "weight", int dim = 0)
        {
            var _weight_norm = new WeightNorm(dim);

            parametrize.register_parametrization(module, name, _weight_norm, @unsafe: true); ////to do

            Action<Dictionary<string, Tensor>, string, Dictionary<string, dynamic>, bool, HashSet<string>, HashSet<string>, List<string>>
                _weight_norm_compat_hook = (state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs) =>
            {
                var g_key = $"{prefix}{name}_g";
                var v_key = $"{prefix}{name}_v";

                if (state_dict.ContainsKey(g_key) && state_dict.ContainsKey(v_key))
                {
                    var original0 = state_dict.pop(g_key);
                    var original1 = state_dict.pop(v_key);

                    state_dict[$"{prefix}parametrizations.{name}.original0"] = original0;
                    state_dict[$"{prefix}parametrizations.{name}.original1"] = original1;
                }
            };

            module._register_load_state_dict_pre_hook(_weight_norm_compat_hook);

            return module;
        }
    }
}
