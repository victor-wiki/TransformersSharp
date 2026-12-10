using PyException.common;
using TorchSharp;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] that works similarly to [`RepetitionPenaltyLogitsProcessor`], but with an *inverse* penalty
    /// that is applied to the tokens present in the prompt.In other words, a penalty above 1.0 increases the odds of
    /// selecting tokens that were present in the prompt.
    /// 
    /// It was designed to avoid hallucination in input-grounded tasks, like summarization. Although originally intended
    /// for encoder-decoder models, it can also be used with decoder-only models like LLMs.
    /// </summary>
    public class EncoderRepetitionPenaltyLogitsProcessor : LogitsProcessor
    {
        public float penalty { get; set; }
        public torch.Tensor encoder_input_ids { get; set; }

        public EncoderRepetitionPenaltyLogitsProcessor(float penalty, torch.Tensor encoder_input_ids)
        {
            if (penalty <= 0)
            {
                throw new ValueError($"`penalty` has to be a strictly positive float, but is {penalty}");
            }

            this.penalty = 1 / penalty;
            this.encoder_input_ids = encoder_input_ids;
        }

        public torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores)
        {
            var score = torch.gather(scores, 1, this.encoder_input_ids);

            // if score < 0 then hallucination penalty has to be multiplied to increase the token probabilities
            score = torch.where(score < 0, score * this.penalty, score / this.penalty);

            var scores_processed = scores.scatter(1, this.encoder_input_ids, score);

            return scores_processed;
        }
    }
}
