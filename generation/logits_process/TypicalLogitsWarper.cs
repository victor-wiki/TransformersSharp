using TorchSharp;
using static TorchSharp.torch;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] that performs typical decoding. Inspired on how humans use language, it prioritizes tokens
    /// whose log probability is close to the entropy of the token probability distribution.This means that the most
    /// likely tokens may be discarded in the process.
    /// 
    /// See [Typical Decoding for Natural Language Generation] (https://huggingface.co/papers/2202.00666) for more information.
    /// </summary>
    public class TypicalLogitsWarper:LogitsProcessor
    {
        public float mass { get; set; }
        public float filter_value { get; set; }
        public int min_tokens_to_keep { get; set; }

        public TypicalLogitsWarper(float mass = 0.9f, float filter_value = float.NegativeInfinity, int min_tokens_to_keep = 1)
        {
            if (!(mass > 0 && mass <= 1))
            {
                throw new ValueError($"`mass` has to be a float in the [0, 1] interval, but is {mass}");
            }

            if (min_tokens_to_keep < 1)
            {
                throw new ValueError($"`min_tokens_to_keep` has to be a positive integer, but is {min_tokens_to_keep}");
            }

            this.mass = mass;
            this.filter_value = filter_value;
            this.min_tokens_to_keep = min_tokens_to_keep;
        }

        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            // calculate entropy
            var normalized = torch.nn.functional.log_softmax(scores, dim: -1);
            var p = torch.exp(normalized);
            var ent = -(normalized * p).nansum(/*-1, keepdim: true*/); ////to do

            // shift and sort
            var shifted_scores = torch.abs((-normalized) - ent);
            var (sorted_scores, sorted_indices) = torch.sort(shifted_scores, descending: false);
            var sorted_logits = scores.gather(-1, sorted_indices);
            var cumulative_probs = sorted_logits.softmax(dim: -1).cumsum(dim: -1);

            // Remove tokens with cumulative mass above the threshold
            var last_ind = (cumulative_probs < this.mass).sum(dim: 1);
            last_ind.clamp_(max: sorted_scores.shape.LastOrDefault() - 1);
            var sorted_indices_to_remove = sorted_scores > sorted_scores.gather(1, last_ind.view(-1, 1));
            sorted_indices_to_remove[TensorIndex.Ellipsis, ..this.min_tokens_to_keep] = 0;
            var indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove);

            var scores_processed = scores.masked_fill(indices_to_remove, this.filter_value);

            return scores_processed;
        }
    }
}
