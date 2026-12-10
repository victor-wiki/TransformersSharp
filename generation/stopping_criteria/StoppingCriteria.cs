using TorchSharp;

namespace TransformersSharp.generation.stopping_criteria
{
    /// <summary>
    /// Abstract base class for all stopping criteria that can be applied during generation.
    /// 
    /// If your stopping criteria depends on the `scores` input, make sure you pass `return_dict_in_generate=True,
    /// output_scores=True` to `generate`.
    /// </summary>
    public abstract class StoppingCriteria
    {
        public abstract torch.Tensor call(torch.Tensor input_ids, List<torch.Tensor> scores, int new_token_length = 1, Dictionary<string, dynamic> kwargs = null);
    }
}
