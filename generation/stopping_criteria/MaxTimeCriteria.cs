using SharpUtility.Extension;
using TorchSharp;

namespace TransformersSharp.generation.stopping_criteria
{
    /// <summary>
    ///  This class can be used to stop generation whenever the full generation exceeds some amount of time. By default, the
    /// time will start being counted when you initialize this function.You can override this by passing an
    /// `initial_time`.
    /// </summary>
    public class MaxTimeCriteria: StoppingCriteria
    {
        public float max_time { get; set; }
        public float initial_timestamp { get; set; }

        public MaxTimeCriteria(float max_time, float? initial_timestamp = null)
        {
            this.max_time = max_time;
            this.initial_timestamp = initial_timestamp is null ? DateTime.Now.GetTotalSeconds(): initial_timestamp.Value;
        }

        public override torch.Tensor call(torch.Tensor input_ids, List<torch.Tensor> scores, int new_token_length = 1, Dictionary<string, dynamic> kwargs = null)
        {
            var is_done = DateTime.Now.GetTotalSeconds() - this.initial_timestamp > this.max_time;

            return torch.full([input_ids.shape[0]], is_done, device: input_ids.device, dtype: torch.@bool);
        }
    }
}
