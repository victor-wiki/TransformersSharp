using SharpUtility.Helper;
using Tiktoken.Encodings;
using Tokenizers.HuggingFace.Tokenizer;

namespace TransformersSharp.conversion
{
    /// <summary>
    /// A general tiktoken converter.
    /// </summary>
    public class TikTokenConverter
    {
        public string vocab_file { get; set; }
        public string pattern { get; set; }
        public bool add_prefix_space { get; set; }
        public List<dynamic> extra_special_tokens { get; set; }


        public TikTokenConverter(string vocab_file = null, string pattern = @"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""",
            bool add_prefix_space = false, dynamic extra_special_tokens = null, Dictionary<string, dynamic> kwargs = null)
        {
            this.vocab_file = vocab_file;
            this.pattern = pattern;
            this.add_prefix_space = add_prefix_space;
            this.extra_special_tokens = ObjectHelper.IsDictionary(extra_special_tokens) ? extra_special_tokens.Keys : extra_special_tokens;
        }

        public static Dictionary<byte[], int> load_tiktoken_bpe(string tiktoken_url)
        {
            var ranks = EncodingLoader.LoadEncodingFromFile("my_encoding.tiktoken").ToDictionary();

            return ranks;
        }

        public (Dictionary<string, int>, List<(string, string)>) extract_vocab_merges_from_model(string tiktoken_url)
        {
            var bpe_ranks = load_tiktoken_bpe(tiktoken_url);

            Dictionary<int, char> byte_encoder = bytes_to_unicode();

            Func<byte[], string> token_bytes_to_string = (b) =>
            {
                string str = System.Text.Encoding.GetEncoding("iso-8859-1").GetString(b);

                return string.Join("", str.Select(item => byte_encoder[(int)item]));
            };

            var merges = new List<(byte[], byte[], int)>();
            var vocab = new Dictionary<string, int>();

            foreach (var (token, rank) in bpe_ranks)
            {
                vocab[token_bytes_to_string(token)] = rank;

                if (token.Length == 1)
                {
                    continue;
                }

                var local = new List<(byte[], byte[], int)>();

                foreach (var index in RangeHelper.GetRange(1, token.Length))
                {
                    var piece_l = token.Take(index).ToArray();
                    var piece_r = token.Skip(index).ToArray();

                    if (bpe_ranks.ContainsKey(piece_l) && bpe_ranks.ContainsKey(piece_r) && bpe_ranks.ContainsKey(Enumerable.Concat(piece_l, piece_r).ToArray()))
                    {
                        local.Add((piece_l, piece_r, rank));
                    }
                }

                local = local.OrderBy(item => (bpe_ranks[item.Item1], bpe_ranks[item.Item2])).ToList();

                merges.AddRange(local);
            }

            merges = merges.OrderBy(item => item.Item3).ToList();

            var merges_result = merges.Select(item => (token_bytes_to_string(item.Item1), token_bytes_to_string(item.Item2))).ToList();

            return (vocab, merges_result);
        }

        /// <summary>
        /// Returns list of utf-8 byte and a mapping to unicode strings. We specifically avoids mapping to whitespace/control
        /// characters the bpe code barfs on.
        /// 
        /// The reversible bpe codes work on unicode strings. This means you need a large # of unicode characters in your vocab
        /// if you want to avoid UNKs. When you're at something like a 10B token dataset you end up needing around 5K for
        /// decent coverage. This is a significant percentage of your normal, say, 32K bpe vocab. To avoid that, we want lookup
        /// tables between utf-8 bytes and unicode strings.
        /// </summary>
        /// <returns></returns>
        public Dictionary<int, char> bytes_to_unicode()
        {
            var bs = Enumerable.Concat(Enumerable.Concat(RangeHelper.GetRange((int)'!', (int)'~' + 1), RangeHelper.GetRange((int)'¡', (int)'¬' + 1)),
                         RangeHelper.GetRange((int)'®', (int)'ÿ' + 1)).ToList();

            var cs = bs.ToList();

            var n = 0;

            foreach (var b in RangeHelper.GetRange((int)Math.Pow(2, 8)))
            {
                if (!bs.Contains(b))
                {
                    bs.Add(b);
                    cs.Add((int)Math.Pow(2, 8) + n);
                    n += 1;
                }
            }

            var cs_char = cs.Select(item => (char)item);

            return bs.Zip(cs_char).ToDictionary();
        }

        public Tokenizer tokenizer()
        {
            var (vocab_scores, merges) = this.extract_vocab_merges_from_model(this.vocab_file);

            Tokenizer tokenizer = null; // new Tokenizer(Tokenizers.HuggingFace.Models.Bpe.BpeModel(vocab_scores, merges, fuse_unk : false)); ////to do

            //if(tokenizer.model.hasattr("ignore_merges")) ////to do
            //{
            //    tokenizer.model.ignore_merges = true;
            //}

            return tokenizer;
        }

        public Tokenizer converted()
        {
            //var tokenizer = this.tokenizer();

            //tokenizer.pre_tokenizer = new Sequence(
            //    new Split(this.pattern, SplitDelimiterBehavior.Isolated, false),
            //    new ByteLevel(addPrefixSpace : this.add_prefix_space, useRegex : false)
            //);

            //tokenizer.decoder = decoders.ByteLevel();

            //if(this.extra_special_tokens is not null)
            //{
            //    tokenizer.AddTokens(
            //        this.extra_special_tokens.Select(item=> new AddedToken() { Content = item, Normalized = false, Special = true })
            //       ,true);
            //}

            //tokenizer.post_processor = processors.ByteLevel(trim_offsets: false);

            //return tokenizer; ////to do

            return null;
        }
    }
}
