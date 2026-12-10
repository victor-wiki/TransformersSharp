using TorchSharp;
using static TorchSharp.torch;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] that performs epsilon-sampling, i.e. restricting to tokens with `prob >= epsilon`. Takes the
    /// largest min_tokens_to_keep tokens if no tokens satisfy this constraint.See[Truncation Sampling as Language Model
    /// Desmoothing](https://huggingface.co/papers/2210.15191) for more information.
    /// </summary>
    public class EpsilonLogitsWarper : LogitsProcessor
    {
        public float epsilon { get; set; }
        public float filter_value { get; set; }
        public int min_tokens_to_keep { get; set; }

        public EpsilonLogitsWarper(float epsilon, float filter_value = float.NegativeInfinity, int min_tokens_to_keep = 1)
        {
            if (epsilon <= 0 || epsilon >= 1)
            {
                throw new ValueError($"`epsilon_cutoff` has to be a float > 0 and < 1, but is {epsilon}");
            }

            if (min_tokens_to_keep < 1)
            {
                throw new ValueError($"`min_tokens_to_keep` has to be a positive integer, but is {min_tokens_to_keep}");
            }

            this.epsilon = epsilon;
            this.filter_value = filter_value;
            this.min_tokens_to_keep = min_tokens_to_keep;
        }

        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            // Determine which indices to remove
            var probabilities = scores.softmax(dim: -1);
            var indices_to_remove = probabilities < this.epsilon;

            // Keep the words with the 'min_tokens_to_keep'-highest probabilities
            var top_k = (int)Math.Min(this.min_tokens_to_keep, scores.size(-1));  // Safety check
            indices_to_remove = indices_to_remove & (scores < torch.topk(scores, top_k).Item1[TensorIndex.Ellipsis, -1, TensorIndex.None]);

            var scores_processed = scores.masked_fill(indices_to_remove, this.filter_value);

            return scores_processed;
        }
    }
}
