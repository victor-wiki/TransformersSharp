using PyException.common;
using TorchSharp;

namespace TransformersSharp.core_model_loading
{
    /// <summary>
    /// Transposes the given tensor along dim0 and dim1.
    /// </summary>
    public class Transpose : ConversionOps
    {
        public int dim0 { get; set; }
        public int dim1 { get; set; }
        public bool check_dims { get; set; }

        public Transpose(int dim0 = 0, int dim1 = 1, bool check_dims = false)
        {
            this.dim0 = dim0;
            this.dim1 = dim1;
            this.check_dims = check_dims;
        }

        public override Dictionary<string, List<torch.Tensor>> convert(Dictionary<string, List<torch.Tensor>> input_dict, List<string> source_patterns, List<string> target_patterns, Dictionary<string, dynamic> kwargs = null)
        {
            var target_pattern = this.get_target_pattern(input_dict, source_patterns, target_patterns);
            var tensors = input_dict.Values.FirstOrDefault();
            var tensor = tensors[0];

            // In this case, always transpose
            if (!this.check_dims)
            {
                return new Dictionary<string, List<torch.Tensor>>() { { target_pattern, new List<torch.Tensor>() { torch.transpose(tensor, dim0: this.dim0, dim1: this.dim1).contiguous() } } };
            }
            // In this case, check the shapes before transposing
            else
            {
                // NOTE: this rely on the first param name, so cannot be used for many-to-one operation
                var expected_shape = kwargs["model"].get_parameter(kwargs["full_layer_name"]).shape;

                // The shapes are the same: do NOT transpose
                if (tensor.shape == expected_shape)
                {
                    return new Dictionary<string, List<torch.Tensor>>() { { target_pattern, new List<torch.Tensor>() { tensor } } };
                }
                else
                {
                    return new Dictionary<string, List<torch.Tensor>>() { { target_pattern, new List<torch.Tensor>() { torch.transpose(tensor, dim0: this.dim0, dim1: this.dim1).contiguous() } } };
                }
            }
        }

        public string get_target_pattern(Dictionary<string, List<torch.Tensor>> input_dict, List<string> source_patterns, List<string> target_patterns)
        {
            if (input_dict.Count != 1)
            {
                throw new ValueError("Undefined Operation encountered!");
            }

            // Here it's the first operation of a chain, so return the source
            if (target_patterns.Count > 1)
            {
                if (source_patterns.Count == 1)
                {
                    return source_patterns[0];
                }
                else
                {
                    throw new ValueError("Undefined Operation encountered!");
                }
            }
            // Here it's the only operation, or the last operation in a chain, so we return the target
            else
            {
                return target_patterns[0];
            }
        }
    }
}
