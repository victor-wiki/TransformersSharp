using TorchSharp;
using static TorchSharp.torch;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// N-grams are groups of "n" consecutive words, characters, or tokens taken from a sequence of text. Given the
    /// sentence: "She runs fast", the bi-grams(n = 2) would be("she", "runs") and("runs", "fast"). In text generation,
    /// avoiding repetitions of word sequences provides a more diverse output.This [`LogitsProcessor`] enforces no
    /// repetition of n-grams by setting the scores of banned tokens to negative infinity which eliminates those tokens
    /// from consideration when further processing the scores. Note that, for decoder-only models like most LLMs, the
    /// prompt is also considered to obtain the n-grams.
    /// [Fairseq](https://github.com/pytorch/fairseq/blob/a07cb6f40480928c9e0548b737aadd36ee66ac76/fairseq/sequence_generator.py#L345).
    /// </summary>
    public class NoRepeatNGramLogitsProcessor : LogitsProcessor
    {
        public int ngram_size { get; set; }

        public NoRepeatNGramLogitsProcessor(int ngram_size)
        {
            if (ngram_size < 0)
            {
                throw new ValueError($"`ngram_size` has to be a strictly positive integer, but is {ngram_size}");
            }

            this.ngram_size = ngram_size;
        }

        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            var cur_len = input_ids.shape.LastOrDefault();

            // No complete ngram yet, so nothing to ban
            if (cur_len < this.ngram_size)
            {
                return scores;
            }

            // An ngram can only be completed by the next token if it starts with the current suffix, so we match that one
            // prefix against every window instead of building all ngrams. A matching window bans its own last token. (The
            // window starting at the prefix needs one token more than we have, so a prefix never bans its own successor.)
            var prefix = input_ids[TensorIndex.Colon, (int)(cur_len + 1 - this.ngram_size)..];
            var windows = input_ids.unfold(dimension: 1, size: this.ngram_size, step: 1);
            var matches = (windows[TensorIndex.Ellipsis, ..^1] == prefix.unsqueeze(1)).all(dim: -1);

            // Non-matching windows go to a spare column past the vocab, where they can't unban another window's token
            var vocab_size = scores.shape.LastOrDefault();
            var banned_mask = scores.new_zeros([scores.shape[0], vocab_size + 1], dtype: torch.@bool);
            banned_mask.scatter_(1, torch.where(matches, windows[TensorIndex.Ellipsis, -1], vocab_size), true);

            return scores.masked_fill(banned_mask[TensorIndex.Colon, ..(int)vocab_size], float.NegativeInfinity);
        }
    }
}
