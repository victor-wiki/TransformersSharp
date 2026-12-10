using TorchSharp;
using static TorchSharp.torch;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] that implements Top-H sampling, a decoding method which adaptively selects a subset of
    /// high-probability tokens based on entropy and cumulative probability constraints.
    /// 
    /// This method dynamically determines how many tokens to keep by analyzing the entropy difference of the selected
    /// distribution, thereby balancing exploration and exploitation.It ensures that generated text maintains both
    /// diversity and coherence.
    /// 
    /// Reference:
    /// For details, see *Top - H Decoding: Adapting the Creativity and Coherence with Bounded Entropy in Text Generation*
    /// (NeurIPS 2025): https://arxiv.org/abs/2509.02510
    /// </summary>
    public class TopHLogitsWarper : LogitsProcessor
    {
        public int top_n { get; set; }
        public float top_h { get; set; }
        public float filter_value { get; set; }

        public TopHLogitsWarper(float top_h, float filter_value = float.NegativeInfinity) : base()
        {
            // input checks
            if (!(top_h > 0 && top_h <= 1))
            {
                throw new ValueError("`top_h` must be in the range (0, 1].");
            }

            // Maximum number of top tokens to consider before applying the entropy-based filter.
            // Acts as a cap for efficiency and numerical stability — increasing this allows more
            // tokens to be evaluated but may slow down generation. Default is 100.
            this.top_n = 100;

            this.top_h = top_h;
            this.filter_value = filter_value;
        }

        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            var (batch_size, vocab_size) = (scores.shape[0], scores.shape[1]);
            var device = scores.device;
            var keep_mask = torch.zeros([batch_size, vocab_size], dtype: torch.@bool, device: device);
            var top_n = (int)Math.Min(this.top_n, vocab_size);

            // 1. Get top-k logits and indices for the whole batch
            var (top_logits, top_idx) = torch.topk(scores, top_n, dim: -1, largest: true, sorted: true);

            // 2. Create a batch of categorical distributions
            var dist = torch.distributions.Categorical(logits : top_logits);
            var probs = dist.probs;
            var log_probs = torch.log(probs);  // dist.log_prob(idx)

            // 3. Calculate the entropy-based threshold tau for the whole batch
            // We unsqueeze tau to enable broadcasting against the cumulative entropy tensor.
            var tau = (dist.entropy() * this.top_h).unsqueeze(-1);

            // 4. Calculate cumulative entropy using torch.cumsum
            // The individual entropy terms (-p * log(p)) are calculated for all top_n tokens at once.
            var entropy_terms = -probs * log_probs;
            var cumulative_entropy = torch.cumsum(entropy_terms, dim: -1);

            // 5. Determine which tokens to keep based on the stopping condition
            // Create a boolean mask for the top_n tokens.
            // Stopping rule: keep adding tokens in order of probability until the cumulative entropy
            // exceeds the threshold τ = H(p) * top_h. This ensures diversity (via entropy) while
            // guaranteeing at least the most probable token is always included.
            var selection_mask = cumulative_entropy <= tau;
            selection_mask[TensorIndex.Colon, 0] = true;

            // 6. Update the final keep_mask for the entire batch in one operation
            // The scatter_ operation efficiently updates the keep_mask at the indices
            // specified by top_idx with the boolean values from selection_mask.
            keep_mask.scatter_(dim: 1, index: top_idx, src: selection_mask);

            // apply filtering
            var scores_processed = scores.clone();
            scores_processed[~keep_mask] = this.filter_value;

            return scores_processed;
        }
    }
}
