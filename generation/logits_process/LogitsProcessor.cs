using TorchSharp;
using TransformersSharp.Extension;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// Abstract base class for all logit processors that can be applied during generation.
    /// </summary>
    public class LogitsProcessor
    {
        // Whether the logit processor is supported by continuous batching.
        // True if it is, False if it is not, None if it is not yet known.
        public virtual bool? supports_continuous_batching { get; set; }

        public virtual torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            throw new NotImplementedException($"{this.GetName()} is an abstract class. Only classes inheriting this class can be called.");
        }
    }
}
