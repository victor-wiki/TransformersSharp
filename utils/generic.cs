using NumSharp;
using SharpUtility.Extension;
using SharpUtility.Helper;
using System.Text.RegularExpressions;
using TorchSharp;
using TorchSharpUtility.Helper;
using TransformersSharp.configuration_utils;
using TransformersSharp.Extension;
using TransformersSharp.modeling_utils;
using TransformersSharp.output_capturing;
using static TorchSharp.torch;

namespace TransformersSharp.utils
{
    public class generic
    {
        // required for @can_return_tuple decorator to work with torchdynamo
        private static bool _is_mlx_available = false;

        static generic()
        {
            if (is_mlx_available())
            {
                _is_mlx_available = true;
            }
        }

        public static bool is_mlx_available()
        {
            return false; ////to do
        }

        public static bool is_numpy_array(dynamic x)
        {
            return x is NDArray;
        }

        public static bool is_torch_tensor(dynamic x)
        {
            return x is Tensor;
        }

        /// <summary>
        /// Split the optional `paged|` prefix from an attention implementation string.
        /// </summary>
        /// <param name="implementation"></param>
        /// <returns></returns>
        public static (bool is_paged, string base_implementation) split_attention_implementation(string implementation)
        {
            if (implementation is null)
            {
                return (false, null);
            }

            var is_paged = implementation.StartsWith("paged|");

            return (is_paged, implementation.RemovePrefix("paged|"));
        }

        /// <summary>
        /// Checks whether some flavor of flash attention is requested or not. Optionally, checks for specific versions of
        /// flash attention. 
        /// </summary>
        /// <param name="config"></param>
        /// <param name="requested_attention_implementation"></param>
        /// <param name="version"></param>
        /// <returns></returns>
        public static bool is_flash_attention_requested(PreTrainedConfig config = null, string requested_attention_implementation = null, dynamic version = null)
        {
            if (config is not null && requested_attention_implementation is not null)
            {
                throw new ValueError("Requested attention implementation is ambiguous: " +
                    "Please pass either the config or the name of the attention implementation, not both.");
            }

            string checked_attention_implementation = null;

            if (config is not null)
            {
                checked_attention_implementation = config.attn_implementation;
            }
            else
            {
                checked_attention_implementation = requested_attention_implementation;
            }

            // theoretically can happen, equivalent to default implementation (sdpa/eager)
            if (checked_attention_implementation is null)
            {
                return false;
            }

            // If a specific version is requested, look for a pattern of type "flash...{version}"
            if (version is not null)
            {
                if (version is int i)
                {
                    version = new List<int>() { i };
                }

                return (version as List<int>).Any(v => Regex.IsMatch(checked_attention_implementation, @".*flash.*" + v.ToString()));
            }

            // Otherwise, just check "flash" is in the attention implementation
            return checked_attention_implementation.Contains("flash");
        }

        /// <summary>
        /// Convert a PyTorch tensor, Numpy array or python list to a Numpy array.
        /// </summary>
        /// <param name="obj"></param>
        /// <returns></returns>
        public static object to_numpy(object obj)
        {
            var framework_to_numpy = new Dictionary<string, Func<object, object>>
            {
                { "pt", (obj) => np.array((obj as Tensor).detach().cpu().data<float>().ToArray()) },
                { "np", (obj)=> obj }
            };

            if (ObjectHelper.IsDictionary(obj))
            {
                return (obj as Dictionary<string, dynamic>).ToDictionary(item => item.Key, item => to_numpy(item.Value));
            }
            else if (ObjectHelper.IsList(obj))
            {
                return np.array((obj as List<dynamic>).ToArray());
            }
            else if (ObjectHelper.IsTuple(obj))
            {
                return np.array(TupleHelper.GetTupleItems(obj).ToArray());
            }

            // This gives us a smart order to test the frameworks with the corresponding tests.
            var framework_to_test_func = _get_frameworks_and_test_func(obj);

            foreach (var (framework, test_func) in framework_to_test_func)
            {
                if (test_func(obj))
                {
                    return framework_to_numpy[framework](obj);
                }
            }

            return obj;
        }

        /// <summary>
        /// Returns an (ordered since we are in Python 3.7+) dictionary framework to test function, which places the framework
        /// we can guess from the repr first, then Numpy, then the others.
        /// </summary>
        /// <param name="x"></param>
        /// <returns></returns>
        private static Dictionary<string, Func<dynamic, bool>> _get_frameworks_and_test_func(object x)
        {
            var framework_to_test = new Dictionary<string, Func<dynamic, bool>>
            {
                { "pt", generic.is_torch_tensor },
                { "np", is_numpy_array },
                { "mlx", is_mlx_array }
            };

            string preferred_framework = infer_framework_from_repr(x);

            // We will test this one first, then numpy, then the others.
            var frameworks = preferred_framework is null ? new List<string>() : [preferred_framework];

            if (preferred_framework != "np")
            {
                frameworks.Add("np");
            }

            string[] array = ArrayHelper.GetArray(preferred_framework, "np");

            frameworks.AddRange(framework_to_test.Keys.Where(f => !array.Contains(f)));

            return frameworks.ToDictionary(f => f, f => framework_to_test[f]);
        }

        /// <summary>
        /// Tries to guess the framework of an object `x` from its repr (brittle but will help in `is_tensor` to try the
        /// frameworks in a smart order, without the need to import the frameworks).
        /// </summary>
        /// <param name="x"></param>
        /// <returns></returns>
        public static string infer_framework_from_repr(object x)
        {
            var representation = x.GetType().ToString();

            if (representation.StartsWith(nameof(TorchSharp)))
            {
                return "pt";
            }
            else if (representation.StartsWith(nameof(NumSharp)))
            {
                return "np";
            }
            else if (representation.StartsWith("mlx")) ////to do
            {
                return "mlx";
            }

            return null;
        }

        /// <summary>
        /// Tests if `x` is a mlx array or not. Safe to call even when mlx is not installed.
        /// </summary>
        /// <param name="x"></param>
        /// <returns></returns>
        private static bool is_mlx_array(dynamic x)
        {
            return !_is_mlx_available ? false : _is_mlx(x);
        }

        private static bool _is_mlx(dynamic x)
        {
            return false; ////to do
        }

        /// <summary>
        /// Convert a PyTorch tensor, Numpy array or python list to a python list.
        /// </summary>
        /// <param name="obj"></param>
        /// <returns></returns>
        public static dynamic to_py_obj(dynamic obj)
        {
            if (obj is int or float)
            {
                return obj;
            }
            else if (ObjectHelper.IsDictionary(obj))
            {
                return (obj as Dictionary<string, dynamic>).ToDictionary(item => item.Key, item => to_py_obj(item.Value));
            }
            else if (ObjectHelper.IsListOrTuple(obj))
            {
                // Only convert directly if all elements are numeric scalars
                if ((obj as List<dynamic>).All(x => x is int or float /*or np.number*/)) ////to do
                {
                    return obj as List<dynamic>;
                }

                // Otherwise recurse element - wise

                return (obj as List<dynamic>).Select(o => to_py_obj(o)).ToList();
            }

            Func<dynamic, dynamic> func = (obj) =>
            {
                if (obj is torch.Tensor t)
                {
                    return TorchHelper.GetArray(t);
                }
                else if (obj is NDArray nd)
                {
                    return TorchHelper.GetArray(nd);
                }

                return obj;
            };

            var framework_to_py_obj = new Dictionary<string, dynamic>()
            {
                { "pt", func},
                { "np", func}
            };

            // This gives us a smart order to test the frameworks with the corresponding tests.
            Dictionary<string, Func<dynamic, bool>> framework_to_test_func = _get_frameworks_and_test_func(obj);

            foreach (var (framework, test_func) in framework_to_test_func)
            {
                if (test_func(obj))
                {
                    return framework_to_py_obj[framework](obj);
                }
            }

            bool isNpNumber = false; // obj is np.number; ////to do

            // tolist also works on 0d np arrays
            if (isNpNumber)
            {
                return obj.tolist();
            }
            else
            {
                return obj;
            }
        }

        public static bool isTrueValue(dynamic value, bool notFalseIsTrue = false)
        {
            if (value is null)
            {
                return false;
            }

            var str = value.ToString().ToLower();

            if (notFalseIsTrue)
            {
                if (str == "false" || str == "0")
                {
                    return false;
                }

                return true;
            }
            else
            {
                return str == "true" || str == "1";
            }
        }

        /// <summary>
        /// Tests if `x` is a torch dtype or not. Safe to call even if torch is not installed.
        /// </summary>
        /// <param name="x"></param>
        /// <returns></returns>
        public static bool is_torch_dtype(dynamic x)
        {
            if (!import_utils.is_torch_available())
            {
                return false;
            }

            if (x is string str)
            {
                return Enum.TryParse(typeof(ScalarType), str, out _);
            }

            return x is ScalarType;
        }

        /// <summary>
        /// Tests if `x` is a torch device or not. Safe to call even if torch is not installed.
        /// </summary>
        /// <param name="x"></param>
        /// <returns></returns>
        public static bool is_torch_device(dynamic x)
        {
            if (!import_utils.is_torch_available())
            {
                return false;
            }

            return x is torch.Device;
        }

        /// <summary>
        /// Decorator to wrap model method, to call output.to_tuple() if return_dict=False passed as a kwarg or
        /// return_dict=False is set in the config.
        /// </summary>
        /// <param name="func"></param>
        /// <returns></returns>
        public static Func<PreTrainedModel, List<dynamic>, Dictionary<string, dynamic>, List<OutputRecorder>> can_return_tuple(Delegate func)
        {
            Func<PreTrainedModel, List<dynamic>, Dictionary<string, dynamic>, List<OutputRecorder>> wrapper = (self, args, kwargs) =>
            {
                var return_dict = self.hasattr("config") ? self.config.return_dict : true;
                var return_dict_passed = kwargs.pop("return_dict", return_dict);

                if (return_dict_passed is not null)
                {
                    return_dict = return_dict_passed;
                }

                var output = func.DynamicInvoke(self, args, kwargs);

                if (return_dict != true && !ObjectHelper.IsListOrTuple(output))
                {
                    //output = output.to_tuple(); ////to do
                }

                return output as List<OutputRecorder>; ////to do
            };

            return wrapper;
        }

        /// <summary>
        /// Decorator using config field (if they exist) as default value for some args and kwargs. Precedence is always
        /// given to the args/kwargs that are explicitly passed.
        /// </summary>
        /// <param name="func"></param>
        public static Func<PreTrainedModel, List<dynamic>, Dictionary<string,dynamic>, dynamic> merge_with_config_defaults(Delegate func)
        {
            Func<PreTrainedModel, List<dynamic>, Dictionary<string, dynamic>, dynamic> wrapper = (self, args, kwargs) =>
            {
                string[] args_with_config_defaults = [
                        "use_cache",
                        "vision_feature_layer",
                        "vision_feature_select_strategy",
                        "vision_aspect_ratio",
                    ];

                foreach (var arg_name in args_with_config_defaults)
                {
                    int? arg_index = null;

                    var parameterNames = func.Method.GetParameters().Select(item => item.Name).ToArray();

                    if(parameterNames.Contains(arg_name))
                    {
                        arg_index = parameterNames.IndexOf(arg_name) - 1; // -1 for self
                    }

                    dynamic arg_value = null;

                    if (arg_index is not null && args.Count > arg_index && args[arg_index.Value] is not null)
                    {
                        arg_value = args[arg_index.Value];
                    }
                    else if(kwargs.get<dynamic>(arg_name) is not null)
                    {
                        arg_value = kwargs[arg_name];
                    }
                    else
                    {
                        arg_value = self.config.getattr<dynamic>(arg_name, null);
                    }

                    if(arg_value is not null)
                    {
                        // Arg-specific handling
                        if(arg_name == "use_cache")
                        {
                            if(self.getattr("gradient_checkpointing", false) && self.training && arg_value is not null)
                            {
                                LogHelper.LogWarnning("`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`.");

                                arg_value = false;
                            }
                        }
                        else if(arg_name == "vision_feature_select_strategy")
                        {
                            dynamic[] valid_strategies = ["default", "full"];

                            if(!valid_strategies.Any(item=>item == arg_value))
                            {
                                LogHelper.LogError("`Unexpected select feature strategy: {arg_value}. Please select from {valid_strategies}.");
                            }
                        }

                        if(arg_index is not null && args.Count > arg_index)
                        {
                            args[arg_index.Value] = arg_value;                    
                        }
                        else
                        {
                            kwargs[arg_name] = arg_value;
                        }
                    }
                }

                // Maybe temporarily overwrite config value to create the correct mask - kwarg takes precedence
                var is_causal = kwargs.get("is_causal", self.config.getattr<bool?>("is_causal", null));

                bool? is_causal_original_value = null;
                bool is_causal_in_config = false;

                if (is_causal is not null)
                {
                    is_causal_in_config = self.config.hasattr("is_causal");

                    if(is_causal_in_config)
                    {
                        is_causal_original_value = self.config.is_causal;
                    }

                    // Set it to both config and kwargs (it's needed in both, and can come from only 1 of the sources)
                    self.config.is_causal = is_causal;

                }

                // Call the original forward with the updated kwargs/config
                dynamic output = null;
                try
                {
                    if(kwargs.get("debug_io", false))
                    {
                        ////to do
                    }
                    else
                    {
                        output = func.DynamicInvoke(self, args, kwargs);
                    }
                }
                // Restore original config value
                finally
                {
                    if(is_causal is not null)
                    {
                        if(is_causal_in_config)
                        {
                            self.config.is_causal = is_causal_original_value;
                        }
                        else
                        {
                            self.config.is_causal = null;
                        }
                    }
                }

                return output;
            };

            return wrapper;
        }
    }
}
