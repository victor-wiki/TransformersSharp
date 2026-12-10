using TorchSharp;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] for temperature (exponential scaling output probability distribution), which effectively means
    /// that it can control the randomness of the predicted tokens. Often used together with [`TopPLogitsWarper`] and
    /// [`TopKLogitsWarper`].
    /// </summary>
    public class TemperatureLogitsWarper : LogitsProcessor
    {
        public float temperature { get; set; }

        public TemperatureLogitsWarper(float temperature)
        {
            if (temperature <= 0)
            {
                throw new ValueError($"`temperature` has to be a strictly positive float, otherwise your next token ");
            }

            this.temperature = temperature;
        }

        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            var scores_processed = scores / this.temperature;

            return scores_processed;
        }
    }
}
