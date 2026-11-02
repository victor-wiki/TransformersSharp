using PyException.common;
using SharpUtility.Extension;
using TorchSharp.Modules;
using TransformersSharp.Extension;
using static TorchSharp.torch;

namespace TransformersSharp.torch_utils
{
    public class parametrize
    {
        /// <summary>
        /// Register a parametrization to a tensor in a module.
        /// </summary>
        /// <param name="module"></param>
        /// <param name="tensor_name"></param>
        /// <param name="parametrization"></param>
        /// <param name="unsafe"></param>
        /// <returns></returns>
        public static nn.Module register_parametrization(ParametrizedConv1d module, string tensor_name, WeightNorm parametrization, bool @unsafe = false)
        {
            parametrization.train(module.training);

            if (is_parametrized(module, tensor_name))
            {
                // Correctness checks.
                // If A is the space of tensors with shape and dtype equal to module.weight
                // we check that parametrization.forward and parametrization.right_inverse are
                // functions from A to A
                if (!@unsafe)
                {
                    var Y = module.getattr<Tensor>(tensor_name);
                    var X = parametrization.forward(Y, null); ////to do

                    if (X.dtype != Y.dtype)
                    {
                        throw new ValueError("Registering a parametrization may not change the dtype of the tensor, unless the `unsafe` flag is enabled.\n" +
                            $"module.{tensor_name}.dtype: {Y.dtype}\n" +
                            $"parametrization(module.{tensor_name}).dtype: {X.dtype}");
                    }

                    if (!X.shape.SequenceEqual(Y.shape))
                    {
                        throw new ValueError("Registering a parametrization may not change the shape of the tensor, unless the `unsafe` flag is enabled.\n" +
                            $"module.{tensor_name}.shape: {Y.shape.ToFridenlyString()}\n" +
                            $"parametrization(module.{tensor_name}).shape: {X.shape.ToFridenlyString()}");
                    }

                    bool hasError = false;

                    dynamic Z = null;

                    try
                    {
                        Z = parametrization.right_inverse(X);  // type: ignore[operator]
                    }
                    catch (Exception ex)
                    {
                        hasError = true;
                    }

                    if (!hasError)
                    {
                        if (Z is not Tensor)
                        {
                            throw new ValueError($"parametrization.right_inverse must return a tensor. Got: {Z.GetType().Name}");
                        }

                        if (Z.dtype != Y.dtype)
                        {
                            throw new ValueError("The tensor returned by parametrization.right_inverse must have the same dtype " +
                                $"as module.{tensor_name}, unless the `unsafe` flag is enabled.\n" +
                                $"module.{tensor_name}.dtype: {Y.dtype}\n" +
                                $"returned dtype: {Z.dtype}");
                        }

                        if (!Z.shape.SequenceEqual(Y.shape))
                        {
                            throw new ValueError("The tensor returned by parametrization.right_inverse must have the same shape " +
                                $"as module.{tensor_name}, unless the `unsafe` flag is enabled.\n" +
                                $"module.{tensor_name}.shape: {Y.shape.ToFridenlyString()}\n" +
                                $"returned shape: {Z.shape.ToFridenlyString()}");
                        }
                    }
                }

                //// add the new parametrization to the parametrization list
                //if (!(module.parametrizations is ModuleDict<nn.Module<Tensor, Tensor>>))
                //{
                //    throw new AssertionError("Expected module.parametrizations to be a ModuleDict, " +
                //        $"got {module.parametrizations.GetType().Name}");
                //}

                ////to do
            }
            else if (module.named_buffers().Any(item => item.name == tensor_name) || module.named_parameters().Any(item => item.name == tensor_name))
            {
                // Set the parametrization mechanism
                // Fetch the original buffer or parameter
                var conv = module as ParametrizedConv1d;
                var original = tensor_name == "weight" ? conv.weight : conv.bias;

                // We create this early to check for possible errors
                var parametrizations = new ParametrizationList<WeightNorm>([parametrization], original, @unsafe: @unsafe);

                // Delete the previous parameter or buffer
                module.RemoveParameter(tensor_name);

                // If this is the first parametrization registered on the module,
                // we prepare the module to inject the property
                if(!parametrize.is_parametrized(module))
                {
                    // Change the class
                    //_inject_new_class(module);

                    // Inject a ``ModuleDict`` into the instance under module.parametrizations
                    module.parametrizations = new ModuleDict<ParametrizationList<WeightNorm>>();
                }

                // Add a property into the class
                //_inject_property(module, tensor_name);

                // Add a ParametrizationList
                if(module.parametrizations is not ModuleDict<ParametrizationList<WeightNorm>>)
                {
                    throw new AssertionError("Expected module.parametrizations to be a ModuleDict, "+
                        $"got {module.parametrizations.GetName()}");
                }

                module.parametrizations.Add(tensor_name, parametrizations);
            }
            else
            {
                throw new ValueError($"Module '{module}' does not have a parameter, a buffer, or a " +
                    $"parametrized element with name '{tensor_name}'");
            }

            return module;
        }

        /// <summary>
        /// Injects a property into module[tensor_name].
        /// 
        /// It assumes that the class in the module has already been modified from its
        /// original one using _inject_new_class and that the tensor under :attr:`tensor_name`
        /// has already been moved out
        /// </summary>
        /// <param name="module"></param>
        /// <param name="tensor_namev"></param>
        private static void _inject_property(nn.Module module, string tensor_name)
        {
            ////to do
        }

        /// <summary>
        /// Set up a module to be parametrized.
        /// 
        /// This works by substituting the class of the module by a class
        /// that extends it to be able to inject a property
        /// </summary>
        /// <param name="module"></param>
        private static void _inject_new_class(nn.Module module)
        {
            ////to do
        }

        /// <summary>
        /// Determine if a module has a parametrization.
        /// </summary>
        /// <param name="module"></param>
        /// <param name="tensor_name"></param>
        /// <param name="leave_parametrized"></param>
        /// <returns></returns>
        public static bool is_parametrized(nn.Module module, string tensor_name = null)
        {
            var parametrizations = module.getattr<ModuleDict<nn.Module>>("parametrizations", null);

            if (parametrizations is null || !(parametrizations is ModuleDict<nn.Module>))
            {
                return false;
            }

            if (tensor_name is null)
            {
                // Check that there is at least one parametrized buffer or Parameter

                return parametrizations.Count > 0;
            }
            else
            {
                return parametrizations.ContainsKey(tensor_name);
            }
        }

        public static void maybe_set(Tensor dest, Tensor src)
        {
            ////to do
        }

        public static void register_parameter_or_buffer(nn.Module module, string name, dynamic X)
        {
            if(X is Parameter)
            {
                module.register_parameter(name, X);
            }
            else
            {
                module.register_buffer(name, X);
            }
        }
    }
}
