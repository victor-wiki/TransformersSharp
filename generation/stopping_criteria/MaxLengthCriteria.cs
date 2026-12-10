using SharpUtility.Helper;
using TorchSharp;

namespace TransformersSharp.generation.stopping_criteria
{
    internal class MaxLengthCriteria : StoppingCriteria
    {
        public long max_length { get; set; }
        public long? max_position_embeddings { get; set; }

        public MaxLengthCriteria(long max_length, long? max_position_embeddings = null)
        {
            this.max_length = max_length;
            this.max_position_embeddings = max_position_embeddings;
        }

        /// <summary>
        /// This class can be used to stop generation whenever the full generated number of tokens exceeds `max_length`. Keep
        /// in mind for decoder-only type of transformers, this will include the initial prompted tokens.
        /// </summary>
        /// <param name="input_ids"></param>
        /// <param name="scores"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        /// <exception cref="NotImplementedException"></exception>
        public override torch.Tensor call(torch.Tensor input_ids, List<torch.Tensor> scores, int new_token_length = 1, Dictionary<string, dynamic> kwargs = null)
        {
            var cur_len = input_ids.shape[1];
            var is_done = cur_len >= this.max_length;

            if(this.max_position_embeddings is not null && !is_done && cur_len > this.max_position_embeddings)
            {
                LogHelper.LogWarnning("This is a friendly reminder - the current text generation call has exceeded the model's predefined " +
                    $"maximum length ({this.max_position_embeddings}). Depending on the model, you may observe " +
                    "exceptions, performance degradation, or nothing at all.");
            }

            return torch.full([input_ids.shape[0]], is_done, device: input_ids.device, dtype: torch.@bool);
        }
    }
}
