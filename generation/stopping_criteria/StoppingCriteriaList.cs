using TorchSharp;

namespace TransformersSharp.generation.stopping_criteria
{
    public class StoppingCriteriaList: List<StoppingCriteria>
    {
        public long? max_length
        {
            get
            {
                foreach(var stopping_criterium in this)
                {
                    if(stopping_criterium is MaxLengthCriteria mc)
                    {
                        return mc.max_length;
                    }
                }

                return null;
            }
        }

        public torch.Tensor call(torch.Tensor input_ids,List<torch.Tensor>  scores, int new_token_length = 1, Dictionary<string,dynamic> kwargs = null)
        {
            var is_done = torch.full([input_ids.shape[0]], false, device: input_ids.device, dtype: torch.@bool);

            foreach(var criteria in this)
            {
                is_done = is_done | criteria.call(input_ids, scores, kwargs: kwargs);
            }

            return is_done;
        }
    }
}
