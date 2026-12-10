using TorchSharp;

namespace TransformersSharp.generation.stopping_criteria
{
    /// <summary>
    /// This class can be used to stop generation whenever assistant model's confidence in its prediction for the current token is lower than the threshold
    /// `model.generation_config.assistant_confidence_threshold` even if the number of speculative tokens (defined by `num_assistant_tokens`) is not yet reached.
    /// </summary>
    public class ConfidenceCriteria: StoppingCriteria
    {
        public float assistant_confidence_threshold { get; set; }

        public ConfidenceCriteria(float assistant_confidence_threshold)
        {
            this.assistant_confidence_threshold = assistant_confidence_threshold;
        }

        public override torch.Tensor call(torch.Tensor input_ids, List<torch.Tensor> scores, int new_token_length = 1, Dictionary<string, dynamic> kwargs = null)
        {
            var probs = scores[-1].softmax(-1);
            var p = probs[0, input_ids[0, -1]].item<int>();

            if(p < this.assistant_confidence_threshold)
            {
                return true;
            }

            return false;
        }
    }
}
