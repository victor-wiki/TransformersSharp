using TorchSharp;

namespace TransformersSharp.core_model_loading
{
    /// <summary>
    /// Base class for weight conversion operations.
    /// </summary>
    public class ConversionOps
    {
        public virtual Dictionary<string, List<torch.Tensor>> convert(Dictionary<string, List<torch.Tensor>> input_dict,
            List<string> source_patterns, List<string> target_patterns, Dictionary<string, dynamic> kwargs = null)
        {
            throw new NotFiniteNumberException();
        }
    }
}
