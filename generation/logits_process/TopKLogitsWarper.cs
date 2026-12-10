using TorchSharp;
using static TorchSharp.torch;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] that performs top-k, i.e. restricting to the k highest probability elements. Often used
    /// together with [`TemperatureLogitsWarper`] and [`TopPLogitsWarper`].
    /// </summary>
    public class TopKLogitsWarper:LogitsProcessor
    {
        public int top_k { get; set; }
        public float filter_value { get; set;  }
        public int min_tokens_to_keep { get; set; }

        public TopKLogitsWarper(int top_k, float filter_value = float.NegativeInfinity, int min_tokens_to_keep =1)
        {
            if(top_k <= 0)
            {
                throw new ValueError($"`top_k` has to be a strictly positive integer, but is {top_k}");
            }

            this.top_k = (int)Math.Max(top_k, min_tokens_to_keep);
            this.filter_value = filter_value;
            this.min_tokens_to_keep = min_tokens_to_keep; // used for CB processor initialization
        }

        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            var top_k = Math.Min(this.top_k, scores.size(-1));// Safety check
            
            // Remove all tokens with a probability less than the last token of the top-k
            var indices_to_remove = scores < torch.topk(scores, (int)top_k).Item1[TensorIndex.Colon, -1, TensorIndex.None];
            var scores_processed = scores.masked_fill(indices_to_remove, this.filter_value);

            return scores_processed;
        }
    }
}
