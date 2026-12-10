using TorchSharp;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] that removes all `nan` and `inf` values to avoid the generation method to fail. Note that using
    /// the logits processor should only be used if necessary since it can slow down the generation method.
    /// 
    /// This logits processor has no `generate` example, as there shouldn't be a correct combination of flags that warrants
    /// its use.
    /// </summary>
    public class InfNanRemoveLogitsProcessor:LogitsProcessor
    {
        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            // set all nan values to 0.0
            var scores_processed = torch.where(scores != scores, 0.0, scores);

            // set all +/-inf values to max/min possible value
            scores_processed = torch.where(scores == float.PositiveInfinity, torch.finfo(scores.dtype).max, scores_processed);
            scores_processed = torch.where(scores == float.NegativeInfinity, torch.finfo(scores.dtype).min, scores_processed);

            return scores_processed;
        }
    }
}
