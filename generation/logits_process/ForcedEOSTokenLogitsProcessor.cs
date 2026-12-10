using TorchSharp;
using static TorchSharp.torch;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] that enforces the specified token as the last generated token when `max_length` is reached.
    /// </summary>
    public class ForcedEOSTokenLogitsProcessor:LogitsProcessor
    {
        public torch.Tensor eos_token_id { get; set; }
        public long max_length { get; set; }

        public ForcedEOSTokenLogitsProcessor(long max_length, dynamic eos_token_id, dynamic device = null)
        {
            device ??= "cpu";

            if (!(eos_token_id is torch.Tensor))
            {
                if (eos_token_id is int)
                {
                    eos_token_id = new int[] { eos_token_id };
                }

                eos_token_id = torch.tensor(eos_token_id);
            }

            this.max_length = max_length;
            this.eos_token_id = eos_token_id;

            if(torch.is_floating_point(eos_token_id) || (eos_token_id < 0).any().item<bool>())
            {
                throw new ValueError($"`eos_token_id` has to be a list of positive integers, but is {eos_token_id}");
            }
        }

        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            var cur_len = input_ids.shape.LastOrDefault();
            var scores_processed = scores;

            if(cur_len == this.max_length - 1)
            {
                scores_processed = torch.full_like(scores, float.NegativeInfinity);
                scores_processed[TensorIndex.Colon, this.eos_token_id] = 0;
            }

            return scores_processed;
        }
    }
}
