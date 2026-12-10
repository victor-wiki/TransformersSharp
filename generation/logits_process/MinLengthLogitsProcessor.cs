using TorchSharp;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] enforcing a min-length by setting EOS probability to 0. Note that, for decoder-only models
    /// like most LLMs, the length includes the prompt.
    /// </summary>
    public class MinLengthLogitsProcessor : LogitsProcessor
    {
        public long min_length { get; set; }
        public torch.Tensor eos_token_id { get; set; }

        public MinLengthLogitsProcessor(long min_length, dynamic eos_token_id, dynamic device = null)
        {
            device ??= "cpu";

            if (min_length < 0)
            {
                throw new ValueError($"`min_length` has to be a non-negative integer, but is {min_length}");
            }

            if (!(eos_token_id is torch.Tensor))
            {
                if (eos_token_id is int)
                {
                    eos_token_id = new int[] { eos_token_id };
                }

                eos_token_id = torch.tensor(eos_token_id, device: device);
            }

            this.min_length = min_length;
            this.eos_token_id = eos_token_id;
        }

        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            var vocab_tensor = torch.arange(scores.shape.LastOrDefault(), device: scores.device);
            var eos_token_mask = torch.isin(vocab_tensor, this.eos_token_id);
            var scores_processed = scores.clone();

            if(input_ids.shape.LastOrDefault() < this.min_length)
            {
                scores_processed = torch.where(eos_token_mask, float.NegativeInfinity, scores);
            }

            return scores_processed;
        }
    }
}
