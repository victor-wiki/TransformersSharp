using PyException.common;
using TorchSharp;

namespace TransformersSharp.core_model_loading
{
    /// <summary>
    /// Applies the permutation required to convert complex RoPE weights to the split sin/cos format.
    /// </summary>
    public class PermuteForRope : ConversionOps
    {
        public string subconfig_key { get; set; }
        public List<string> permute_layer_names { get; set; }
        public bool inverse { get; set; }
        public dynamic config { get; set; }

        public PermuteForRope(string subconfig_key = null, List<string> permute_layer_names = null, bool inverse = false)
        {
            this.subconfig_key = subconfig_key;
            this.permute_layer_names = permute_layer_names;
            this.inverse = inverse;
        }

        public override Dictionary<string, List<torch.Tensor>> convert(Dictionary<string, List<torch.Tensor>> input_dict, List<string> source_patterns, List<string> target_patterns, Dictionary<string, dynamic> kwargs = null)
        {
            var output = new Dictionary<string, List<torch.Tensor>>();

            foreach (var item in input_dict)
            {
                var key = item.Key;
                var tensors = item.Value;

                // Permute q and key weights back (skip biases) to match original RoPE implementation
                if (!permute_layer_names.Any(name => key.Contains(name)))
                {
                    output[key] = tensors;
                    continue;
                }

                if (tensors.Count != 1)
                {
                    throw new ValueError("PermuteForRope expects a single tensor per key.");
                }

                output[key] = tensors.Select(item => this._apply(item)).ToList();
            }

            return output;
        }

        private torch.Tensor _apply(torch.Tensor tensor)
        {
            var dim0 = tensor.shape[0];
            config = this.config;

            if (this.subconfig_key is not null)
            {
                config = this.config.getattr(this.subconfig_key, this.config);
            }

            var n_heads = config.getattr("num_attention_heads", 1);
            var half_head = (int)Math.Floor(dim0 * 1.0 / n_heads / 2);
            var head_shape = this.inverse ? (2, half_head) : (half_head, 2);

            if (tensor.ndim == 2)
            {
                tensor = tensor.view(n_heads, head_shape.Item1, head_shape.Item2, tensor.shape[1]);
                tensor = tensor.transpose(1, 2).reshape(dim0, tensor.shape.LastOrDefault());
            }
            else if (tensor.ndim == 1)
            {
                tensor = tensor.view(n_heads, head_shape.Item1, head_shape.Item2);
                tensor = tensor.transpose(1, 2).reshape(dim0);
            }

            return tensor;
        }
    }
}
