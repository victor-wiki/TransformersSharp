using TorchSharp;
using static TorchSharp.torch;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] that exponentially increases the score of the `eos_token_id` after `start_index` has been
    /// reached. This allows generating shorter sequences without having a hard cutoff, allowing the `eos_token` to be
    /// predicted in a meaningful position.
    /// </summary>
    public class ExponentialDecayLengthPenalty:LogitsProcessor
    {
        public long regulation_start { get; set; }
        public float regulation_factor { get; set; }
        public torch.Tensor eos_token_id { get; set; }

        public ExponentialDecayLengthPenalty((int,float) exponential_decay_length_penalty, dynamic eos_token_id, long input_ids_seq_length)
        {
            this.regulation_start = exponential_decay_length_penalty.Item1 + input_ids_seq_length;
            this.regulation_factor = exponential_decay_length_penalty.Item2;

            if (!(eos_token_id is torch.Tensor))
            {
                if (eos_token_id is int)
                {
                    eos_token_id = new int[] { eos_token_id };
                }

                eos_token_id = torch.tensor(eos_token_id);
            }

            this.eos_token_id = eos_token_id;

            if(torch.is_floating_point(eos_token_id) || (eos_token_id < 0).any())
            {
                throw new ValueError($"`eos_token_id` has to be a list of positive integers, but is {eos_token_id}");
            }
        }

        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            var cur_len = input_ids.shape.LastOrDefault();
            this.eos_token_id = this.eos_token_id.to(scores.device);
            var penalties = torch.zeros_like(scores);
            var scores_processed = scores;

            if(cur_len > this.regulation_start)
            {
                var penalty_idx = cur_len - this.regulation_start;

                // To support negative logits we compute the penalty of the absolute value and add to the original logit
                var penalty = torch.abs(scores[TensorIndex.Colon, this.eos_token_id]) * (Math.Pow(this.regulation_factor, penalty_idx) - 1);
                
                penalties[TensorIndex.Colon, this.eos_token_id] = penalty;
                scores_processed = scores + penalties;
            }

            return scores_processed;
        }
    }
}
