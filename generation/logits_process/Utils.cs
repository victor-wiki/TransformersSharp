using SharpUtility.Extension;
using SharpUtility.Helper;
using TorchSharp;
using TorchSharpUtility.Helper;

namespace TransformersSharp.generation.logits_process
{
    public class Utils
    {
        /// <summary>
        /// Assume ngram_size=2 and prev_input_ids=tensor([[40, 2883, 2712, 4346]]). The output of generated ngrams look like
        /// this {(40,): [2883], (2883,): [2712], (2712,): [4346]}.
        /// </summary>
        /// <param name="ngram_size"></param>
        /// <param name="prev_input_ids"></param>
        /// <param name="num_hypos"></param>
        internal static List<Dictionary<string,List<int>>> _get_ngrams(int ngram_size, torch.Tensor prev_input_ids, long num_hypos)
        {
            // Initialize an empty list of dictionaries, one for each hypothesis (index) in the range of num_hypos
            var generated_ngrams = Enumerable.Repeat<Dictionary<string, List<int>>>(new Dictionary<string, List<int>>(), (int)num_hypos).ToList();

            foreach(var idx in RangeHelper.GetRange((int)num_hypos))
            {
                var gen_tokens = TorchHelper.GetInt32Array(prev_input_ids[idx].tolist());
                var generated_ngram = generated_ngrams[idx];

                // Loop through each n-gram of size ngram_size in the list of tokens (gen_tokens)
                var list = new List<List<int>>();

                foreach(var i in RangeHelper.GetRange(ngram_size))
                {
                    list.Add(gen_tokens.Skip(i).ToList());
                }

                var zipped = list.FirstOrDefault().MultiZip(list.Skip(1), items=> items.ToList());

                foreach(var ngram in zipped)
                {
                    var prev_ngram_tuple = string.Join(",", ngram.SkipLast(1).ToList());

                    generated_ngram[prev_ngram_tuple] = EnumerableHelper.Concat(generated_ngram.GetValueOrDefault(prev_ngram_tuple, new List<int>()), [ngram.LastOrDefault()]);
                }
            }

            return generated_ngrams;
        }

        /// <summary>
        /// Determines the banned tokens for the current hypothesis based on previously generated n-grams.
        /// </summary>
        /// <param name=""></param>
        /// <param name=""></param>
        /// <param name=""></param>
        /// <param name=""></param>
        /// <returns></returns>
        internal static List<int> _get_generated_ngrams(Dictionary<string, List<int>> banned_ngrams, torch.Tensor prev_input_ids, int ngram_size, long cur_len)
        {
            // Before decoding the next token, prevent decoding of ngrams that have already appeared
            var start_idx = cur_len + 1 - ngram_size;
            var ngram_idx = string.Join("," ,TorchHelper.GetInt32Array(prev_input_ids[(int)start_idx..(int)cur_len].tolist()));
            
            return banned_ngrams.GetValueOrDefault(ngram_idx, []);
        }
    }
}
