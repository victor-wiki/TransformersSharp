using SharpUtility.Helper;
using TorchSharp;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] that enforces constrained generation and is useful for prefix-conditioned constrained
    /// generation. See [Autoregressive Entity Retrieval](https://huggingface.co/papers/2010.00904) for more information.
    /// </summary>
    public class PrefixConstrainedLogitsProcessor:LogitsProcessor
    {
        private Func<int, torch.Tensor, List<int>> _prefix_allowed_tokens_fn = null;
        private long _num_beams;

        public PrefixConstrainedLogitsProcessor(Func<int,torch.Tensor, List<int>> prefix_allowed_tokens_fn, long num_beams)
        {
            this._prefix_allowed_tokens_fn = prefix_allowed_tokens_fn;
            this._num_beams = num_beams;
        }

        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            var mask = torch.full_like(scores, float.NegativeInfinity);
            var batch_size = (int)Math.Floor(input_ids.shape[0] * 1.0 / this._num_beams);

            foreach(var batch_id in RangeHelper.GetRange(batch_size))
            {
                foreach(var beam_id in RangeHelper.GetRange((int)this._num_beams))
                {
                    var sent = input_ids[batch_id * this._num_beams + beam_id];
                    var prefix_allowed_tokens = this._prefix_allowed_tokens_fn(batch_id, sent);

                    if(prefix_allowed_tokens.Count == 0)
                    {
                        throw new ValueError($"`prefix_allowed_tokens_fn` returned an empty list for batch ID {batch_id}." +
                                             $"This means that the constraint is unsatisfiable. Please check your implementation" +
                                             $"of `prefix_allowed_tokens_fn` ");
                    }

                    mask[batch_id * this._num_beams + beam_id, prefix_allowed_tokens.ToArray()] = 0;
                }
            }

            var scores_processed = scores + mask;

            return scores_processed;
        }
    }
}
