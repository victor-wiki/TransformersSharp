using PyException.common;
using SharpUtility.Helper;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.Extension;
using TransformersSharp.Helper;
using static TorchSharp.torch;

namespace TransformersSharp.torch_utils
{
    /// <summary>
    /// A sequential container that holds and manages the original parameters or buffers of a parametrized :class:`torch.nn.Module`.
    /// </summary>
    public class ParametrizationList<T> : ModuleList<T> where T : WeightNorm
    {
        public Tensor original;
        public Tensor original0;
        public Tensor original1;
        public bool @unsafe { get; set; }
        public bool is_tensor { get; private set; }
        public int ntensors { get; private set; }

        public ParametrizationList(T[] modules, Tensor original, bool @unsafe = false) : base(modules)
        {
            // We require this because we need to treat differently the first parametrization
            // This should never throw, unless this class is used from the outside
            if (modules.Length == 0)
            {
                throw new ValueError("ParametrizationList requires one or more modules.");
            }

            this.@unsafe = @unsafe;

            // In plain words:
            // module.weight must keep its dtype and shape.
            // Furthermore, if there is no right_inverse or the right_inverse returns a tensor,
            // this should be of the same dtype as the original tensor
            //
            // We check that the following invariants hold:
            // X = module.weight
            // Y = param.right_inverse(X)
            // assert isinstance(Y, Tensor) or
            //           (isinstance(Y, collections.abc.Sequence) and all(isinstance(t, Tensor) for t in Y))
            // Z = param(Y) if isinstance(Y, Tensor) else param(*Y)
            //    # Consistency checks
            // assert X.dtype == Z.dtype and X.shape == Z.shape
            //    # If it has one input, this allows to be able to use set_ to be able to
            //    # move data to/from the original tensor without changing its id (which is what the
            //    # optimizer uses to track parameters)
            //if isinstance(Y, Tensor)
            // assert X.dtype == Y.dtype
            // Below we use original = X, new = Y
            var original_shape = original.shape;
            var original_dtype = original.dtype;
            dynamic @new = original.clone();

            // Compute new
            using (torch.no_grad())
            {
                foreach (var module in this.Reverse()) // type: ignore[call-overload]
                {
                    if (module is WeightNorm weightNorm)
                    {
                        try
                        {
                            @new = weightNorm.right_inverse(@new);  // type: ignore[operator]
                        }
                        catch (Exception ex)
                        {
                        }
                    }
                    // else, or if it throws, we assume that right_inverse is the identity
                }
            }

            if (@new is not Tensor && !ObjectHelper.IsTuple(@new))
            {
                throw new ValueError("'right_inverse' must return a Tensor or a Sequence of tensors (list, tuple...). " +
                    $"Got {@new.GetName()}");
            }

            // Set the number of original tensors
            this.is_tensor = @new is Tensor;
            this.ntensors = this.is_tensor ? 1 : LengthHelper.GetLength(@new);

            // Register the tensor(s)
            if (this.is_tensor)
            {
                // pyrefly: ignore [missing-attribute]
                if (original.dtype != @new.dtype)
                {
                    throw new ValueError("When `right_inverse` outputs one tensor, it may not change the dtype.\n" +
                        $"original.dtype: {original.dtype}\n" +
                        // pyrefly: ignore [missing-attribute]
                        $"right_inverse(original).dtype: {@new.dtype}");
                }

                // pyrefly: ignore [missing-attribute]
                if (original.device != @new.device)
                {
                    throw new ValueError("When `right_inverse` outputs one tensor, it may not change the device.\n" +
                        $"original.device: {original.device}\n" +
                        // pyrefly: ignore [missing-attribute]
                        $"right_inverse(original).device: {@new.device}");
                }

                // Set the original to original so that the user does not need to re-register the parameter
                // manually in the optimiser
                using (torch.no_grad())
                {
                    // pyrefly: ignore [bad-argument-type]
                    parametrize.maybe_set(original, @new);
                }

                parametrize.register_parameter_or_buffer(this, "original", original);
            }
            else
            {
                List<object> items = TupleHelper.GetTupleItems(@new);

                bool requires_grad = original.requires_grad;

                for (var i = 0; i < items.Count; i++)
                {
                    var originali = items[i];
                    Parameter p = null;

                    if (originali is CustomClassBase)
                    {
                        ////to do
                    }
                    else if (originali is Tensor t)
                    {
                        // If the original tensor was a Parameter that required grad, we expect the user to
                        // add the new parameters to the optimizer after registering the parametrization
                        // (this is documented)
                        if (original is Parameter)
                        {
                            p = torch.nn.Parameter(t, requires_grad);
                        }

                        if (p is not null)
                        {
                            p.requires_grad_(requires_grad);
                        }
                        else
                        {
                            t.requires_grad_(requires_grad);
                        }

                        parametrize.register_parameter_or_buffer(this, $"original{i}", p ?? t);
                    }
                    else
                    {
                        throw new ValueError("'right_inverse' must return a Tensor or a Sequence of tensors " +
                            "(list, tuple...). " +
                            $"Got element {i} of the sequence with type {originali.GetName()}.");
                    }
                }
            }

            if (!this.@unsafe)
            {
                // Consistency checks:
                // Since f : A -> B, right_inverse : B -> A, Z and original should live in B
                // Z = forward(right_inverse(original))
                ////to do
            }
        }

        /// <summary>
        /// Call the ``right_inverse`` methods of the parametrizations in the inverse registration order.
        /// 
        /// Then, it stores the result in ``this.original`` if ``right_inverse`` outputs one tensor
        /// or in ``this.original0``, ``this.original1``, ... if it outputs several.
        /// </summary>
        /// <param name="value"></param>
        public void right_inverse(dynamic value)
        {
            // All the exceptions in this function should almost never throw.
            // They could throw if, for example, right_inverse function returns a different
            // dtype when given a different input, which should most likely be caused by a
            // bug in the user's code
            using (torch.no_grad())
            {
                // See https://github.com/pytorch/pytorch/issues/53103
                foreach (var module in this.Reverse()) // type: ignore[call-overload]
                {
                    var method = MethodHelper.GetMethod(module.GetType(), "right_inverse");

                    if (method != null)
                    {
                        value = method.Invoke(module, [value]) as Tensor; // type: ignore[operator]
                    }
                    else
                    {
                        throw new RuntimeError($"parametrization {module.GetName()} does not implement " +
                            "right_inverse.");
                    }
                }

                if (this.is_tensor)
                {
                    // These exceptions should only throw when a right_inverse function does not
                    // return the same dtype for every input, which should most likely be caused by a bug
                    if (value is not Tensor)
                    {
                        throw new ValueError($"`right_inverse` should return a tensor. Got {value.GetName()}");
                    }

                    if (value.dtype != this.original.dtype)
                    {
                        throw new ValueError($"The tensor returned by `right_inverse` has dtype {value.dtype} " +
                            $"while `original` has dtype {this.original.dtype}");
                    }

                    // We know that the result is going to have the same dtype
                    parametrize.maybe_set(this.original, value);
                }
                else
                {
                    if (!ObjectHelper.IsListOrTuple(value))
                    {
                        throw new ValueError("'right_inverse' must return a sequence of tensors. " +
                            $"Got {value.GetName()}.");
                    }

                    var len = LengthHelper.GetLength(value);

                    if (len != this.ntensors)
                    {
                        throw new ValueError("'right_inverse' must return a sequence of tensors of length " +
                            $"{this.ntensors}. Got a sequence of length {len}.");
                    }

                    List<object> items = TupleHelper.GetTupleItems(value);

                    for (var i = 0; i < items.Count; i++)
                    {
                        var tensor = items[i];
                        var name = $"original{i}";

                        var original_i = tensor is Parameter ? this.named_parameters().FirstOrDefault(item => item.name == name).parameter :
                            this.named_buffers().FirstOrDefault(item => item.name == name).buffer;

                        if (tensor is CustomClassBase)
                        {
                            ////to do
                        }
                        else if (tensor is Tensor t)
                        {
                            if (original_i.dtype != t.dtype)
                            {
                                throw new ValueError($"Tensor {i} returned by `right_inverse` has dtype {t.dtype} " +
                                    $"while `original{i}` has dtype {original_i.dtype}");
                            }

                            parametrize.maybe_set(original_i, t);
                            continue;
                        }

                        throw new ValueError("'right_inverse' must return a sequence of tensors " +
                            $"or reference-type opaques. Got element {i} of type " +
                            $"{tensor.GetName()}.");
                    }
                }
            }
        }

        public torch.Tensor forward()
        {
            Tensor x = null;

            var module = this.FirstOrDefault();
            var method = MethodHelper.GetMethod(module.GetType(), "forward");

            Func<object[], Tensor> invoke = (tensors) =>
            {
                return method.Invoke(module, tensors) as Tensor;
            };

            // Unpack the originals for the first parametrization
            if (this.is_tensor)
            {
                x = invoke([this.original]);
            }
            else
            {
                List<Tensor> tensors = new List<Tensor>();

                foreach (var i in RangeHelper.GetRange(this.ntensors))
                {
                    var name = $"original{i}";

                    var tensor = this.named_parameters().FirstOrDefault(item => item.name == name).parameter ??
                                 this.named_buffers().FirstOrDefault(item => item.name == name).buffer;

                    tensors.Add(tensor);
                }

                x = invoke(tensors.ToArray());
            }

            // It's not possible to call this[1:] here, so we have to be a bit more cryptic
            // Also we want to skip all non-integer keys
            var curr_idx = 1;

            while (this.hasattr(curr_idx.ToString()))
            {
                module = this[curr_idx];

                x = invoke([x]);

                curr_idx += 1;
            }

            return x;
        }
    }
}
