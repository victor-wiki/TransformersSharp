using PyException.common;
using SharpUtility.Helper;
using TorchSharp;

namespace TransformersSharp.core_model_loading
{
    public class ErnieSplitAndDecoupleTextVisionExperts : ConversionOps
    {
        public int stack_dim { get; set; }
        public int concat_dim { get; set; }

        public ErnieSplitAndDecoupleTextVisionExperts(int stack_dim = 0, int concat_dim = 1)
        {
            this.stack_dim = stack_dim;
            this.concat_dim = concat_dim;
        }

        public override Dictionary<string, List<torch.Tensor>> convert(Dictionary<string, List<torch.Tensor>> input_dict, List<string> source_patterns, List<string> target_patterns, Dictionary<string, dynamic> kwargs = null)
        {
            var fused_modules = target_patterns.Count;
            var valid_keys = input_dict.Keys;
            var split_tensors = new List<torch.Tensor>();

            foreach (var key in source_patterns)
            {
                if (!valid_keys.Contains(key))
                {
                    throw new ValueError($"Expected pattern {key} in collected tensors but only found tensors for: {valid_keys}");
                }

                // Assuming that we get single sized lists here to index with 0
                split_tensors.AddRange(input_dict[key][0].chunk(fused_modules, dim: this.concat_dim));
            }

            var decoupled = new Dictionary<string, List<torch.Tensor>>();

            var idx = 0;

            foreach (var key in target_patterns)
            {
                var tensor_groups = split_tensors.Select(tensor_group => torch.unbind(tensor_group[idx], dim: this.stack_dim).ToList()).ToList();

                var tensor_list = tensor_groups;
                var targets = RangeHelper.GetRange(tensor_list.Count).Select(i => key.Replace("*", $"{i}")).ToList();

                for (var i = 0; i < targets.Count; i++)
                {
                    decoupled.Add(targets[i], tensor_list[i]);
                }

                idx++;
            }

            return decoupled;
        }
    }
}
