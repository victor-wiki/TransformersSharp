using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;
using System.Reflection;
using TorchSharp.Modules;

namespace TransformersSharp.activations
{
    public class ActivationGlobal
    {
        public static readonly OrderedDictionary<string, dynamic> ACT2CLS = new OrderedDictionary<string, dynamic>()
        {
            {"gelu", typeof(GELUActivation) },
            {"gelu_10", (typeof(ClippedGELUActivation), new Dictionary<string,dynamic>() { { "min", -10 }, { "max", 10 } }) },
            {"gelu_fast", typeof(FastGELUActivation) },
            {"gelu_new", typeof(NewGELUActivation) },
            {"gelu_python", (typeof(GELUActivation), new Dictionary<string,dynamic>{{"use_gelu_python", true} }) },
            {"gelu_pytorch_tanh", typeof(GELUTanh) },
            {"gelu_python_tanh", (typeof(GELUTanh), new Dictionary<string,dynamic>() { { "use_gelu_tanh_python", true } }) },
            {"gelu_accurate", typeof(AccurateGELUActivation)},
            {"hardswish", typeof(Hardswish)}, //nn.Hardswish()
            {"laplace", typeof(LaplaceActivation)},
            {"leaky_relu", typeof(LeakyReLU)}, //nn.LeakyReLU
            {"linear", typeof(LinearActivation)},
            {"mish", typeof(MishActivation)},
            {"quick_gelu", typeof(QuickGELUActivation)},
            {"relu", typeof(ReLU)}, //nn.ReLU
            {"relu2", typeof(ReLUSquaredActivation)},
            {"relu6", typeof(ReLU6)}, //nn.ReLU6
            {"sigmoid", typeof(Sigmoid)}, //nn.Sigmoid
            {"silu", typeof(SiLUActivation) },
            {"sqrtsoftplus", typeof(SqrtSoftplusActivation)},
            {"swish", typeof(SiLU)}, //nn.SiLU
            {"tanh", typeof(Tanh)}, // nn.Tanh
            {"prelu", typeof(PReLU)}, //nn.PReLU
            {"xielu", typeof(XIELUActivation)}
        };

        public static dynamic get_activation(string activation_string)
        {
            if (ACT2CLS.ContainsKey(activation_string))
            {
                dynamic value = ACT2CLS[activation_string];
                Type type = null;
                Dictionary<string, dynamic> kwargs = null;

                if (ObjectHelper.IsTuple(value))
                {
                    type = value.Item1;
                    kwargs = value.Item2;
                }
                else
                {
                    type = value;
                    kwargs = new Dictionary<string, dynamic>();
                }

                var parameters = type.GetConstructors().FirstOrDefault().GetParameters();
                var callingParameters = new List<object>();

                foreach (ParameterInfo parameter in parameters)
                {
                    var v = kwargs.GetValueOrDefault(parameter.Name);

                    callingParameters.Add(v is null ? ValueHelper.GetValue(parameter.DefaultValue) : v);
                }

                if (parameters.Count() > 0)
                {
                    return Activator.CreateInstance(type, callingParameters.ToArray());
                }
                else
                {
                    return Activator.CreateInstance(type);
                }
            }
            else
            {
                throw new KeyError($"function {activation_string} not found in ACT2FN mapping {ACT2CLS.Keys.ToFridenlyString()}");
            }
        }
    }
}
