using PyException.common;
using SharpUtility.Extension;
using TorchSharp;

namespace TransformersSharp.core_model_loading
{
    /// <summary>
    /// Merge a list of tensors into a single tensor along the first dimension.
    /// We explicitly define this because for EP or TP you want to make sure you know what you are doing!
    /// </summary>
    public class MergeModulelist : ConversionOps
    {
        public int dim { get; set; }

        public MergeModulelist(int dim = 0)
        {
            this.dim = dim;
        }

        public override Dictionary<string, List<torch.Tensor>> convert(Dictionary<string, List<torch.Tensor>> input_dict, List<string> source_patterns, List<string> target_patterns, Dictionary<string, dynamic> kwargs = null)
        {
            var input_size = input_dict.Count;
            var merged = new Dictionary<string, List<torch.Tensor>>();

            foreach (var source_pattern in input_dict.Keys)
            {
                // Immediately free the input dict, so that we do not keep many copies simultaneously - otherwise we have to
                // wait for this function to return to be able to clean-up, and if the size of the input_dict is larger than 1
                // (such as the MoEs' gate_proj/up_proj merging), we are wasting quite some memory
                var tensors = input_dict.pop(source_pattern);
                var target_pattern = this.get_target_pattern(input_size, source_pattern, target_patterns);

                // DecompressExperts pre-allocates a stacked tensor to avoid holding N individual
                // decompressed tensors simultaneously.  Pass it through to skip the redundant copy
                // that torch.stack would otherwise make.
                merged[target_pattern] = new List<torch.Tensor>() { torch.stack(tensors, dim: this.dim) };
            }

            return merged;
        }

        public string get_target_pattern(int input_size, string source_pattern, List<string> target_patterns)
        {
            // Here it's a single operation, so we use the target
            if(input_size == 1)
            {
                if(target_patterns.Count ==1)
                {
                    return target_patterns[0];
                }
                else
                {
                    throw new ValueError("Undefined Operation encountered!");
                }
            }
            // Here it's the first operation in a chain, so we use the source as they were replaced before in the chain
            else
            {
                return source_pattern;
            }             
        }
    }
}
