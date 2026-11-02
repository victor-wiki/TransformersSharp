using PyException.common;
using SharpUtility.Helper;
using TorchSharp;

namespace TransformersSharp.core_model_loading
{
    public class ErnieFuseAndSplitTextVisionExperts:ConversionOps
    {
        public int stack_dim { get; set; }
        public int concat_dim { get; set; }

        public ErnieFuseAndSplitTextVisionExperts(int stack_dim=0, int concat_dim=1)
        {
            this.stack_dim = stack_dim;
            this.concat_dim = concat_dim;
        }
        
        public override Dictionary<string, List<torch.Tensor>> convert(Dictionary<string, List<torch.Tensor>> input_dict, List<string> source_patterns, List<string> target_patterns, Dictionary<string, dynamic> kwargs = null)
        {
            var valid_keys = input_dict.Keys;
            var split_and_fused = new Dictionary<string, List<torch.Tensor>>();

            foreach(var key in source_patterns)
            {
                if(!valid_keys.Contains(key))
                {
                    throw new ValueError($"Expected pattern {key} in collected tensors but only found tensors for: {valid_keys}");
                }

                var tensors = input_dict.GetValueOrDefault(key) ?? new List<torch.Tensor>();
                var split_tensor_lists = this.split_list_into_chunks(tensors, chunks: target_patterns.Count);

                var stacked_tensors = split_tensor_lists.Select(tensor_group => torch.stack(tensor_group.ToArray(), dim: this.stack_dim));

                var idx = 0;

                foreach(var tensor_group in stacked_tensors)
                {
                    split_and_fused[target_patterns[idx]].Add(tensor_group);

                    idx++;
                }
            }

            foreach(var (k,v) in split_and_fused)
            {
                split_and_fused[k] = new List<torch.Tensor>() { torch.cat(v, dim: this.concat_dim) };
            }

            return split_and_fused;
        }

        public List<List<torch.Tensor>> split_list_into_chunks(List<torch.Tensor> tensor_list, int chunks =2)
        {
            var split_size = (int)Math.Ceiling(tensor_list.Count *1.0 / chunks);  // best effort split size

            return RangeHelper.GetRange(chunks).Select(i => tensor_list.Skip(i * split_size).Take(((i + 1) * split_size) - (i * split_size)).ToList()).ToList();
        }
    }
}
