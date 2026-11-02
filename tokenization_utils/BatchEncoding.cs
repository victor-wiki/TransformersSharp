using NumSharp;
using SharpUtility.Helper;
using TorchSharp;
using TransformersSharp.Helper;
using TransformersSharp.Model;
using TransformersSharp.utils;
using static TorchSharp.torch;
using Encoding = TransformersSharp.tokenizers.Encoding;

namespace TransformersSharp.tokenization_utils
{
    public class BatchEncoding : Dictionary<string, dynamic>
    {
        private List<Encoding> _encodings = null;
        private int? _n_sequences = null;

        public BatchEncoding(Dictionary<string, dynamic> data, List<Encoding> encodings = null, string tensor_type = null, bool prepend_batch_axis = false, int? n_sequences = null) : base(data)
        {
            this._encodings = encodings;

            if (n_sequences is null && encodings is not null && encodings.Count > 0)
            {
                n_sequences = encodings[0].n_sequences;
            }

            this._n_sequences = n_sequences;

            this.convert_to_tensors(tensor_type: tensor_type, prepend_batch_axis: prepend_batch_axis);
        }

        /// <summary>
        /// Convert the inner content to tensors.
        /// </summary>
        /// <param name="tensor_type"></param>
        /// <param name="prepend_batch_axis"></param>
        /// <returns></returns>
        public BatchEncoding convert_to_tensors(string tensor_type = null, bool prepend_batch_axis = false)
        {
            if (tensor_type is null)
            {
                return this;
            }

            Func<dynamic, bool> is_tensor = null;
            Func<dynamic, ScalarType?, dynamic> as_tensor = null;

            if (tensor_type == TensorType.PYTORCH)
            {
                if (!import_utils.is_torch_available())
                {
                    throw new NotSupportedException("Unable to convert output to PyTorch tensors format, PyTorch is not installed.");
                }

                as_tensor = (value, dtype) =>
                {
                    if (ObjectHelper.IsList(value) && LengthHelper.GetLength(value) > 0 && value[0] is NDArray)
                    {
                        return null; //// torch.from_array(); ////to do
                    }

                    if (tokenization_utils_base.flatten(value as List<dynamic>) > 0 && dtype is null)
                    {
                        dtype = torch.int64;
                    }

                    return torch.tensor(value, dtype: dtype);
                };

                is_tensor = torch.is_tensor;
            }
            else if (tensor_type == TensorType.MLX)
            {
                if (!import_utils.is_mlx_available())
                {
                    throw new NotImplementedException("Unable to convert output to MLX tensors format, MLX is not installed.");
                }

                ////to do
            }
            else
            {
                as_tensor = (value, dtype) =>
                {
                    if (ObjectHelper.IsListOrTuple(value) && LengthHelper.GetLength(value) > 0 && (ObjectHelper.IsListOrTuple(value[0]) || value[0] is NDArray))
                    {
                        var value_lens = (value as List<dynamic>).Select(val => LengthHelper.GetLength(val)).ToList();

                        if (value_lens.ToHashSet().Count() > 1 && dtype is null)
                        {
                            // we have a ragged list so handle explicitly
                            var list = (value as List<dynamic>).Select(val => np.asarray(val)).ToList(); ////to do

                            value = as_tensor(list, ScalarType.Float32); ////to do
                        }
                    }

                    if (tokenization_utils_base.flatten(value as List<dynamic>) == 0 && dtype is null)
                    {
                        dtype = ScalarType.Int64;
                    }

                    return np.asarray(value, dtype: dtype == ScalarType.Int64 ? np.int64 : null);
                };

                is_tensor = generic.is_numpy_array;
            }

            // Do the tensor conversion in batch
            foreach (var item in this)
            {
                var key = item.Key;
                var value = item.Value;

                try
                {
                    if (prepend_batch_axis)
                    {
                        value = new List<dynamic>() { value };
                    }

                    Tensor tensor = null;

                    if (!is_tensor(value))
                    {
                        tensor = as_tensor(value, null);

                        this[key] = tensor;
                    }
                }
                catch (Exception ex)
                {
                    if (key == "overflowing_tokens")
                    {
                        throw new ValueError("Unable to create tensor returning overflowing tokens of different lengths. " +
                            "Please see if a fast version of this tokenizer is available to have this feature available.");
                    }

                    throw new ValueError("Unable to create tensor, you should probably activate truncation and/or padding with" +
                        " 'padding=True' 'truncation=True' to have batched tensors with the same length. Perhaps your" +
                        $" features (`{key}` in this case) have excessive nesting (inputs type `list` where type `int` is" +
                        " expected).");

                }
            }

            return this;
        }
    }
}
