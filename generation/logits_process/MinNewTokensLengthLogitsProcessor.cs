using TorchSharp;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] enforcing a min-length of new tokens by setting EOS (End-Of-Sequence) token probability to 0.
    /// Contrarily to [`MinLengthLogitsProcessor`], this processor ignores the prompt.
    /// </summary>
    public class MinNewTokensLengthLogitsProcessor: LogitsProcessor
    {
        public long prompt_length_to_skip { get; set; }
        public long min_new_tokens { get; set; }
        public torch.Tensor eos_token_id { get; set; }


        public MinNewTokensLengthLogitsProcessor(long prompt_length_to_skip, int min_new_tokens, dynamic eos_token_id, dynamic device = null)
        {
            device ??= "cpu";

            if(prompt_length_to_skip< 0 || min_new_tokens<0)
            {
                throw new ValueError($"`prompt_length_to_skip` and  `min_new_tokens` must be a positive integer.");
            }

            if (!(eos_token_id is torch.Tensor))
            {
                if (eos_token_id is int)
                {
                    eos_token_id = new int[] { eos_token_id };
                }

                eos_token_id = torch.tensor(eos_token_id);
            }

            this.prompt_length_to_skip = prompt_length_to_skip;
            this.min_new_tokens = min_new_tokens;
            this.eos_token_id = eos_token_id;
        }

        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            var new_tokens_length = input_ids.shape.LastOrDefault() - this.prompt_length_to_skip;
            var scores_processed = scores.clone();
            var vocab_tensor = torch.arange(scores.shape.LastOrDefault(), device: scores.device);
            var eos_token_mask = torch.isin(vocab_tensor, this.eos_token_id);

            if(new_tokens_length < this.min_new_tokens)
            {
                scores_processed = torch.where(eos_token_mask, float.NegativeInfinity, scores);
            }

            return scores_processed;
        }
    }
}
