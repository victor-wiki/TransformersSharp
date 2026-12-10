using TorchSharp;
using static TorchSharp.torch;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] that enforces the specified token as the first generated token. Used with encoder-decoder models.
    /// 
    /// </summary>
    public class ForcedBOSTokenLogitsProcessor: LogitsProcessor
    {
        public long bos_token_id { get; set; }

        public ForcedBOSTokenLogitsProcessor(long bos_token_id)
        {
            this.bos_token_id = bos_token_id;
        }

        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            var cur_len = input_ids.shape.LastOrDefault();
            var scores_processed = scores;

            if(cur_len == 1)
            {
                scores_processed = torch.full_like(scores, float.NegativeInfinity);
                scores_processed[TensorIndex.Colon, this.bos_token_id] = 0;
            }

            return scores_processed;
        }
    }
}
