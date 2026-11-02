using TorchSharp;

namespace TransformersSharp.core_model_loading
{
    /// <summary>
    /// Deinterleaves a tensor along `dim` by splitting in two and transposing. Reshapes param back to its original size.
    /// </summary>
    public class Interleave : ConversionOps
    {
        public int dim { get; set; }
        public bool inverse { get; set; }

        public Interleave(int dim = 0, bool inverse = false)
        {
            this.dim = dim;
            this.inverse = inverse;
        }

        public override Dictionary<string, List<torch.Tensor>> convert(Dictionary<string, List<torch.Tensor>> input_dict, List<string> source_patterns, List<string> target_patterns, Dictionary<string, dynamic> kwargs = null)
        {
            var tensor = input_dict.Values.FirstOrDefault()[0];

            // Split into two in given dim and transpose to interleave along it
            var shape = tensor.shape.ToList();

            if (this.inverse)
            {
                shape[this.dim] = 2;

                shape[this.dim + 1] = (long)Math.Floor(shape[this.dim] / 2.0);
            }
            else
            {
                shape[this.dim] = (long)Math.Floor(shape[this.dim] / 2.0);
                shape[this.dim + 1] = 2;
            }

            tensor = tensor.reshape(shape.ToArray()).transpose(this.dim, this.dim + 1).reshape(tensor.shape).contiguous();

            return new Dictionary<string, List<torch.Tensor>>() { { target_patterns[0], new List<torch.Tensor>() { tensor } } };
        }
    }
}
