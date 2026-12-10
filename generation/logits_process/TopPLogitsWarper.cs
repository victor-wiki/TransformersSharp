using TorchSharp;
using static TorchSharp.torch;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] that performs top-p, i.e. restricting to top tokens summing to prob_cut_off <= prob_cut_off.
    /// Often used together with [`TemperatureLogitsWarper`] and [`TopKLogitsWarper`].
    /// </summary>
    public class TopPLogitsWarper : LogitsProcessor
    {
        public override bool? supports_continuous_batching { get; set; } = true;
        public float top_p { get; set; }
        public float filter_value { get; set; }
        public int min_tokens_to_keep { get; set; }

        public TopPLogitsWarper(float top_p, float filter_value = float.NegativeInfinity, int min_tokens_to_keep = 1)
        {
            if (top_p < 0 || top_p > 1.0)
            {
                throw new ValueError($"`top_p` has to be a float > 0 and < 1, but is {top_p}");
            }

            if (min_tokens_to_keep < 1)
            {
                throw new ValueError($"`min_tokens_to_keep` has to be a positive integer, but is {min_tokens_to_keep}");
            }

            this.top_p = top_p;
            this.filter_value = filter_value;
            this.min_tokens_to_keep = min_tokens_to_keep;
        }

        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            var (sorted_logits, sorted_indices) = torch.sort(scores, descending: false);
            var cumulative_probs = sorted_logits.softmax(dim: -1).cumsum(dim: -1);

            // Remove tokens with cumulative top_p above the threshold (token with 0 are kept)
            var sorted_indices_to_remove = cumulative_probs <= (1 - this.top_p);
            
            // Keep at least min_tokens_to_keep
            sorted_indices_to_remove[TensorIndex.Ellipsis, ^this.min_tokens_to_keep..] = 0;

            // scatter sorted tensors to original indexing
            var indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove);
            var scores_processed = scores.masked_fill(indices_to_remove, this.filter_value);

            return scores_processed;
        }
    }
}
