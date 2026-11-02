using PyException.common;
using SharpUtility.Helper;
using TorchSharp;

namespace TransformersSharp.core_model_loading
{
    /// <summary>
    /// Split a tensor along `dim` into equally sized chunks. Additionally, `num_shards_attribute` is a config field to read
    /// to know how many tensors to chunk into. Useful when concatenating an arbitrary number of tensors.
    /// </summary>
    public class Chunk : ConversionOps
    {
        public int dim { get; set; }
        public string num_shards_attribute { get; set; }

        public Chunk(int dim = 0, string num_shards_attribute = null)
        {
            this.dim = dim;
            this.num_shards_attribute = num_shards_attribute;
        }

        public override Dictionary<string, List<torch.Tensor>> convert(Dictionary<string, List<torch.Tensor>> input_dict, List<string> source_patterns, List<string> target_patterns, Dictionary<string, dynamic> kwargs = null)
        {
            if (input_dict.Count > 1)
            {
                throw new ValueError("Undefined Operation encountered");
            }

            var tensors = input_dict.Values.FirstOrDefault();
            var tensor = tensors[0];
            var targets = this.get_target_patterns(target_patterns, kwargs);
            var num_shards = targets.Count;

            Dictionary<string, List<torch.Tensor>> results = new Dictionary<string, List<torch.Tensor>>();

            var chunks = torch.chunk(tensor, num_shards, dim: this.dim).Select(chunk => chunk.contiguous()).ToList();

            for (var i = 0; i < targets.Count; i++)
            {
                results.Add(targets[i], new List<torch.Tensor>() { chunks[i] }); ////to do
            }

            return results;
        }

        public List<string> get_target_patterns(List<string> target_patterns, Dictionary<string, dynamic> kwargs = null)
        {
            if (this.num_shards_attribute is null)
            {
                return target_patterns;
            }
            // In this case we need to use the config to know how many chunks to create
            else
            {
                if (target_patterns.Count > 1)
                {
                    throw new ValueError("Undefined Operation encountered");
                }

                var subconfig = kwargs["config"].get_text_config();

                var num_shards = subconfig.getattr(this.num_shards_attribute);

                target_patterns = (RangeHelper.GetRange(num_shards) as int[]).Select(i => target_patterns[0].Replace("*", i.ToString())).ToList();

                return target_patterns;
            }
        }

    }
}
