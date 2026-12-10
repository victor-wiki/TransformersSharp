using TorchSharp;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] for normalizing the scores using log-softmax. It's important to normalize
    /// the scores during beam search, after applying the logits processors or warpers, since the search algorithm used in
    /// this library doesn't do it (it only does it before, but they may need re-normalization) but it still supposes that
    /// the scores are normalized when comparing the hypotheses.
    /// </summary>
    public class LogitNormalization:LogitsProcessor
    {
        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            var scores_processed = scores.log_softmax(dim: -1);

            return scores_processed;
        }
    }
}
