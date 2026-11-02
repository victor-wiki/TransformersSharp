using PyException.common;
using SharpUtility.Extension;
using TorchSharp;

namespace TransformersSharp.core_model_loading
{
    /// <summary>
    /// Concatenate tensors along `dim`. Additionally, if concatenating an aribitrary number of tensors, `num_shards_attribute` is
    /// a config field to read to know how many tensors to recreate when using the opposite Ops.
    /// </summary>
    public class Concatenate : ConversionOps
    {
        public int dim { get; set; }
        public string num_shards_attribute { get; set; }

        public Concatenate(int dim = 0, string num_shards_attribute = null)
        {
            this.dim = dim;
            this.num_shards_attribute = num_shards_attribute;
        }

        public override Dictionary<string, List<torch.Tensor>> convert(Dictionary<string, List<torch.Tensor>> input_dict, List<string> source_patterns, List<string> target_patterns, Dictionary<string, dynamic> kwargs = null)
        {
            var target_pattern = this.get_target_pattern(target_patterns);
            var all_tensors = new List<torch.Tensor>();

            // Very important to keep the relative order of the source patterns here, so we iterate over them not the
            // input directly as it's unordered! Skip patterns that prior ops in the chain (e.g. `Fp8Dequantize`)
            // have already consumed and dropped from `input_dict`.
            foreach (var source_pattern in source_patterns)
            {
                if (!input_dict.ContainsKey(source_pattern))
                {
                    continue;
                }

                // Immediately free the input_dict, so that we do not keep many copies simultaneously - otherwise we have to
                // wait for this function to return to be able to clean-up, which will not get garbage collected as fast as if
                // everything is freed right now
                var tensors = input_dict.pop(source_pattern);

                all_tensors.AddRange(tensors);
            }

            return new Dictionary<string, List<torch.Tensor>>() { { target_pattern, new List<torch.Tensor>() { torch.cat(all_tensors, dim: this.dim) } } };
        }

        public string get_target_pattern(List<string> target_patterns)
        {
            // Here we always return the target pattern
            if (target_patterns.Count > 1)
            {
                throw new ValueError("Undefined Operation encountered!");
            }

            return target_patterns[0];
        }
    }
}
