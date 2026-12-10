using TorchSharp;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`SuppressTokensAtBeginLogitsProcessor`] suppresses a list of tokens as soon as the `generate` function starts
    /// generating using `begin_index` tokens.This should ensure that the tokens defined by `begin_suppress_tokens` are
    /// not generated at the beginning.Originally created for
    /// [Whisper] (https://huggingface.co/docs/transformers/model_doc/whisper).
    /// </summary>
    public class SuppressTokensAtBeginLogitsProcessor: LogitsProcessor
    {
        public torch.Tensor begin_suppress_tokens { get; set; }
        public long? begin_index { get; set; }

        public SuppressTokensAtBeginLogitsProcessor(List<int> begin_suppress_tokens, long? begin_index = null, dynamic device = null)
        {
            device ??= "cpu";

            this.begin_suppress_tokens = torch.tensor(begin_suppress_tokens.ToArray(), device: device);
            this.begin_index = begin_index;
        }

        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            var vocab_tensor = torch.arange(scores.shape.LastOrDefault(), device: scores.device);
            var suppress_token_mask = torch.isin(vocab_tensor, this.begin_suppress_tokens.to(scores.device));

            var scores_processed = scores;

            if (input_ids.shape.LastOrDefault() == this.begin_index)
            {
                scores_processed = torch.where(suppress_token_mask, float.NegativeInfinity, scores);
            }

            return scores_processed;
        }        
    }
}
