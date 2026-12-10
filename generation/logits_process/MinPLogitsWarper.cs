using TorchSharp;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] that performs min-p, i.e. keeps all tokens that are above a minimum probability, scaled by the
    /// probability of the most likely token.As a result, the filter becomes more aggressive in the presence of
    /// high-probability tokens, which is a sign of a confident output that we shouldn't deviate from.
    /// 
    /// Often used together with [`TemperatureLogitsWarper`]. Used as an alternative to[`TopPLogitsWarper`] and
    /// [`TopKLogitsWarper`].
    /// 
    /// Created by @menhguin and @kalomaze (github handles). Code adapted from[this external PR](https://github.com/oobabooga/text-generation-webui/pull/4449/files)
    /// </summary>
    public class MinPLogitsWarper:LogitsProcessor
    {
        public float min_p { get; set; }
        public float filter_value { get; set; }
        public int min_tokens_to_keep { get; set; }

        public MinPLogitsWarper(float min_p, float filter_value = float.NegativeInfinity, int min_tokens_to_keep = 1)
        {
            if (!(min_p > 0 && min_p <= 1))
            {
                throw new ValueError($"`min_p` has to be a float in the [0, 1] interval, but is {min_p}");
            }

            if (min_tokens_to_keep < 1)
            {
                throw new ValueError($"`min_tokens_to_keep` has to be a positive integer, but is {min_tokens_to_keep}");
            }

            this.min_p = min_p;
            this.filter_value = filter_value;
            this.min_tokens_to_keep = min_tokens_to_keep;
        }

        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            // Convert logits to probabilities
            var probs = torch.softmax(scores, dim: -1);

            // Get the probability of the top token for each sequence in the batch
            var top_probs = probs.amax([-1], keepdim: true);

            // Calculate the actual min_p threshold by scaling min_p with the top token's probability
            var scaled_min_p = this.min_p * top_probs;

            // Create a mask for tokens that have a probability less than the scaled min_p
            var tokens_to_remove = probs < scaled_min_p;

            // Keep at least min_tokens_to_keep tokens (clip k to vocab size if needed, avoids index out of range)
            var k = (int)Math.Min(this.min_tokens_to_keep, probs.shape.LastOrDefault());
            var sorted_indices = torch.topk(probs, k, dim: -1).indices;

            tokens_to_remove.scatter_(-1, sorted_indices, false);

            var scores_processed = scores.masked_fill(tokens_to_remove, this.filter_value);

            return scores_processed;
        }
    }
}
