using SharpUtility.Helper;
using TorchSharp;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] that works similarly to [`NoRepeatNGramLogitsProcessor`], but applied exclusively to prevent
    /// the repetition of n-grams present in the prompt.
    ///
    /// It was designed to promote chattiness in a language model, by preventing the generation of n-grams present in
    /// previous conversation rounds.
    /// </summary>
    public class EncoderNoRepeatNGramLogitsProcessor : LogitsProcessor
    {
        public int ngram_size { get; set; }
        public long batch_size { get; set; }
        public List<Dictionary<string,List<int>>> generated_ngrams { get; set; }

        public EncoderNoRepeatNGramLogitsProcessor(int encoder_ngram_size, torch.Tensor encoder_input_ids)
        {
            if (encoder_ngram_size < 0)
            {
                throw new ValueError($"`encoder_ngram_size` has to be a strictly positive integer, but is {encoder_ngram_size}");
            }

            this.ngram_size = encoder_ngram_size;

            if(encoder_input_ids.shape.Length == 1)
            {
                encoder_input_ids = encoder_input_ids.unsqueeze(0);
            }

            this.batch_size = encoder_input_ids.shape[0];
            this.generated_ngrams = logits_process.Utils._get_ngrams(encoder_ngram_size, encoder_input_ids, this.batch_size);
        }

        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            // B x num_beams
            var num_hypos = scores.shape[0];
            var num_beams = Math.Floor(num_hypos *1.0 / this.batch_size);
            var cur_len = input_ids.shape.LastOrDefault();
            var scores_processed = scores.clone();
            var banned_batch_tokens = new List<List<int>>();

            foreach (var hypo_idx in RangeHelper.GetRange((int)num_hypos))
            {
                banned_batch_tokens.Add(logits_process.Utils._get_generated_ngrams(this.generated_ngrams[(int)Math.Floor(hypo_idx / num_beams)], input_ids[hypo_idx], this.ngram_size, cur_len));
            }

            int i = 0;

            foreach(var banned_tokens in banned_batch_tokens)
            {
                scores_processed[i, banned_tokens.ToArray()] = float.NegativeInfinity;

                i++;
            }

            return scores_processed;
        }
    }
}
