using TorchSharp;
using static TorchSharp.torch;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] that prevents the repetition of previous tokens through a penalty. This penalty is applied at
    /// most once per token.Note that, for decoder-only models like most LLMs, the considered tokens include the prompt
    /// by default.
    /// </summary>
    public class RepetitionPenaltyLogitsProcessor: LogitsProcessor
    {
        public float penalty { get; set; }
        public int? prompt_ignore_length { get; set; }
        public torch.Tensor logits_indices { get; set; }
        public torch.Tensor cu_seq_lens_q { get; set; }

        public RepetitionPenaltyLogitsProcessor(float penalty, int? prompt_ignore_length = null)
        {
            if (prompt_ignore_length < 0)
            {
                throw new ValueError($"`prompt_ignore_length` has to be a positive integer, but is {prompt_ignore_length}");
            }

            this.penalty = penalty;
            this.prompt_ignore_length = prompt_ignore_length;
            this.logits_indices = null;
            this.cu_seq_lens_q = null;
        }

        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            if (this.prompt_ignore_length > 0)
            {
                input_ids = input_ids[TensorIndex.Colon, this.prompt_ignore_length.Value..];
            }

            if (scores.dim() == 3)
            {
                if (this.logits_indices is not null && this.cu_seq_lens_q is not null)
                {
                    var last_positions = this.logits_indices;
                    var last_scores = scores[0, last_positions, TensorIndex.Colon];

                    // Prepare token mask
                    var token_mask = torch.zeros_like(last_scores, dtype: torch.@bool);
                    var cu_seq_lens = this.cu_seq_lens_q;
                    var lengths = cu_seq_lens[1..] - cu_seq_lens[..^1];
                    var seq_indices = torch.repeat_interleave(torch.arange(lengths.shape[0], device: input_ids.device), lengths);

                    token_mask[seq_indices, input_ids] = true;

                    // Apply penalty
                    var penalty_scores = torch.where(last_scores < 0, last_scores * this.penalty, last_scores / this.penalty);

                    scores[0, last_positions, TensorIndex.Colon] = torch.where(token_mask, penalty_scores, last_scores);
                }
                else
                {
                    var (batch_size, seq_len, vocab_size) = (scores.shape[0], scores.shape[1], scores.shape[2]);
                    var last_scores = scores[TensorIndex.Colon, -1, TensorIndex.Colon];
                    var token_mask = torch.zeros_like(last_scores, dtype: torch.@bool);

                    if (input_ids.dim() == 1)
                    {
                        var unique_tokens = torch.unique(input_ids);
                        token_mask.scatter_(1, unique_tokens.Item1.unsqueeze(0), true);
                    }
                    else
                    {
                        token_mask.scatter_(1, input_ids, true);
                    }

                    // if last_scores < 0 then repetition penalty has to be multiplied to reduce the token probabilities
                    var penalty_scores = torch.where(last_scores < 0, last_scores * this.penalty, last_scores / this.penalty);

                    scores[TensorIndex.Colon, -1, TensorIndex.Colon] = torch.where(token_mask, penalty_scores, last_scores);
                }

                return scores;
            }

            if (input_ids.dim() == 1)
            {
                input_ids = input_ids.unsqueeze(1);
            }

            var score = torch.gather(scores, 1, input_ids);

            // if score < 0 then repetition penalty has to be multiplied to reduce the token probabilities
            score = torch.where(score < 0, score * this.penalty, score / this.penalty);
            var scores_processed = scores.scatter(1, input_ids, score);

            return scores_processed;
        }
    }
}
