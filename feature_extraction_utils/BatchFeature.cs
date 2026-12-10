using NumSharp;
using SharpUtility.Extension;
using SharpUtility.Helper;
using TorchSharp;
using TorchSharpUtility.Helper;
using TransformersSharp.Helper;
using TransformersSharp.Model;
using TransformersSharp.utils;
using static TorchSharp.torch;

namespace TransformersSharp.feature_extraction_utils
{
    /// <summary>
    /// Holds the output of the [`~SequenceFeatureExtractor.pad`] and feature extractor specific `__call__` methods.
    /// This class is derived from a python dictionary and can be used as a dictionary.
    /// </summary>
    public class BatchFeature : Dictionary<string, dynamic>
    {
        public List<string> skip_tensor_conversion { get; set; }


        public BatchFeature(Dictionary<string, dynamic> data = null, string tensor_type = null, List<string> skip_tensor_conversion = null) : base(data)
        {
            this.skip_tensor_conversion = skip_tensor_conversion;
            this.convert_to_tensors(tensor_type: tensor_type);
        }

        /// <summary>
        /// Convert the inner content to tensors.
        /// </summary>
        /// <param name="tensor_type"></param>
        /// <param name="skip_tensor_conversion"></param>
        /// <returns></returns>
        public BatchFeature convert_to_tensors(string tensor_type = null, List<string> skip_tensor_conversion = null)
        {
            if (tensor_type is null)
            {
                return this;
            }

            var (is_tensor, as_tensor) = this._get_is_as_tensor_fns(tensor_type);
            skip_tensor_conversion ??= this.skip_tensor_conversion;

            foreach (var (key, value) in this)
            {
                // Skip keys explicitly marked for no conversion
                if (skip_tensor_conversion != null && skip_tensor_conversion.Contains(key))
                {
                    continue;
                }

                // Skip values that are not array-like
                if (!_is_tensor_or_array_like(value))
                {
                    continue;
                }

                try
                {
                    dynamic tensor = null;

                    if (!is_tensor(value))
                    {
                        var result = as_tensor(value, null);

                        tensor = result;

                        this[key] = tensor;
                    }
                }
                catch (Exception ex)
                {
                    if (key == "overflowing_values")
                    {
                        throw new ValueError($"Unable to create tensor for '{key}' with overflowing values of different lengths. " +
                            $"Original error: {ex.Message}");
                    }

                    throw new ValueError($"Unable to convert output '{key}' (type: {value.GetType().Name}) to tensor: {ex.Message}\n" +
                       "You can try:\n" +
                       "  1. Use padding=True to ensure all outputs have the same shape\n" +
                       "  2. Set return_tensors=None to return Python objects instead of tensors");

                }
            }

            return this;
        }

        /// <summary>
        /// Check if a value is array-like (includes ragged arrays)
        /// </summary>
        /// <param name="value"></param>
        /// <returns></returns>
        private bool _is_tensor_or_array_like(dynamic value)
        {
            if (generic.is_numpy_array(value))
            {
                return true;
            }

            if (generic.is_torch_tensor(value))
            {
                return true;
            }

            if (value is int or float or bool or NDArray)
            {
                return true;
            }

            if (ObjectHelper.IsListOrTuple(value))
            {
                if (LengthHelper.GetLength(value) == 0)
                {
                    // consider empty list or nested list as array-like
                    return true;
                }

                return _is_tensor_or_array_like(value[0]);
            }

            return false;
        }

        private (Func<dynamic, bool>, Func<dynamic, string, dynamic>) _get_is_as_tensor_fns(string tensor_type = null)
        {
            if (tensor_type is null)
            {
                return (null, null);
            }

            Func<dynamic, bool> is_tensor = null;
            Func<dynamic, string, dynamic> as_tensor = null;

            // # Convert to TensorType
            if (tensor_type == TensorType.PYTORCH)
            {
                if (!import_utils.is_torch_available())
                {
                    throw new NotSupportedException("Unable to convert output to PyTorch tensors format, PyTorch is not installed.");
                }

                as_tensor = (value, dtype) =>
                {
                    if (torch.is_tensor(value))
                    {
                        return value as Tensor;
                    }

                    // stack list of tensors if tensor_type is PyTorch (# torch.tensor() does not support list of tensors)
                    if (ObjectHelper.IsListOrTuple(value) && LengthHelper.GetLength(value) > 0 && torch.is_tensor(value[0]))
                    {
                        return torch.stack(value);
                    }

                    if (ObjectHelper.IsListOrTuple(value) && LengthHelper.GetLength(value) > 0)
                    {
                        if (value[0] is NDArray nd)
                        {
                            //value = np.array(value[0]);
                            value = np.vstack(value.ToArray());
                        }
                        else if (ObjectHelper.IsListOrTuple(value) && LengthHelper.GetLength(value) > 0 && value[0][0] is NDArray)
                        {
                            //value = np.array(value[0][0] as NDArray);
                            value = np.vstack(value.ToArray()); ////to do
                        }
                    }

                    if (value is NDArray nda)
                    {
                        if (nda.shape.Length == 1)
                        {
                            return torch.from_array(nda.ToArray<float>());
                        }
                        else if (nda.shape.Length == 2)
                        {
                            return torch.from_array(TorchHelper.Get2DimensonArray<float>(nda));
                        }
                        else if(nda.shape.Length == 3)
                        {
                            return torch.from_array(TorchHelper.Get3DimensonArray<float>(nda));
                        }
                        else
                        {
                            throw new NotImplementedException();
                        }
                    }
                    else
                    {
                        return torch.tensor(value);
                    }
                };

                is_tensor = generic.is_torch_tensor;
            }
            else
            {
                as_tensor = (value, dtype) =>
                {
                    List<dynamic> items = null;

                    if (ObjectHelper.IsListOrTuple(value) && (ObjectHelper.IsListOrTuple(value[0]) || value[0] is NDArray))
                    {
                        var value_lens = new List<int>();

                        if (ObjectHelper.IsList(value))
                        {
                            if (value is List<dynamic>)
                            {
                                items = value as List<dynamic>;
                            }
                            else if (value is List<NDArray> lnd)
                            {
                                items = new List<dynamic>();

                                items.AddRange(value as List<NDArray>);
                            }

                            value_lens.AddRange(items.Select(item => (int)LengthHelper.GetLength(item)));
                        }
                        else if (ObjectHelper.IsTuple(value))
                        {
                            items = TupleHelper.GetTupleItems(value);

                            value_lens.AddRange(items.Select(item => (int)LengthHelper.GetLength(item)));
                        }

                        if (value_lens.Count > 1 && dtype is null)
                        {
                            // we have a ragged list so handle explicitly
                            value = as_tensor(items.Select(item => np.asarray(item as dynamic)).ToArray(), "object");
                        }
                    }

                    return np.stack(items.Select(item => item as NDArray).ToArray(), axis: 0, dtype:dtype); // np.asarray(array, dtype: dtype);                   
                };

                is_tensor = generic.is_numpy_array;
            }

            return (is_tensor, as_tensor);
        }

        public BatchFeature to(List<dynamic> args = null, Dictionary<string, dynamic> kwargs = null)
        {
            args ??= new List<dynamic>();
            kwargs ??= new Dictionary<string, dynamic>();

            var device = kwargs.get<string>("device");
            var non_blocking = kwargs.get("non_blocking", false);

            // Check if the args are a device or a dtype
            if (device is null && args.Count > 0)
            {
                // device should be always the first argument
                var arg = args[0];

                if (generic.is_torch_dtype(arg))
                {

                }
                else if (arg is string || generic.is_torch_device(arg) || arg is int)
                {
                    device = arg;
                }
                else
                {
                    // it's something else
                    throw new ValueError($"Attempting to cast a BatchFeature to type {arg}. This is not supported.");
                }
            }

            Func<dynamic, dynamic> maybe_to = null;

            // We cast only floating point tensors to avoid issues with tokenizers casting `LongTensor` to `FloatTensor`
            maybe_to = (v) =>
            {
                // check if v is a floating point tensor
                if (v is torch.Tensor && device is not null)
                {
                    return (v as torch.Tensor).to(device: device, non_blocking: non_blocking);
                }
                // recursively handle lists and tuples
                else if (ObjectHelper.IsListOrTuple(v))
                {
                    var items = v as List<dynamic>;

                    for (var i = 0; i < items.Count; i++)
                    {
                        items[i] = maybe_to(items[i]);
                    }
                }               

                return v;
            };

            var dict = this.ToDictionary(item => item.Key, item => maybe_to(item.Value));

            this.Clear();

            foreach (var (key, value) in dict)
            {
                this.Add(key, value);
            }

            return this;
        }
    }
}
