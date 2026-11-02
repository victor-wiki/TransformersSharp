using NaturalSort.Extension;
using SharpUtility.Helper;
using System.Numerics;
using System.Text.RegularExpressions;

namespace TransformersSharp.tokenization_utils
{
    public class tokenization_utils_base
    {
        private static string _re_tokenizer_file = @"tokenizer\.(.*)\.json";
        // Slow tokenizers used to be saved in three separated files
        public const string SPECIAL_TOKENS_MAP_FILE = "special_tokens_map.json";
        public const string ADDED_TOKENS_FILE = "added_tokens.json";
        public const string TOKENIZER_CONFIG_FILE = "tokenizer_config.json";

        // Fast tokenizers (provided by HuggingFace tokenizer's library) can be saved in a single file
        public const string FULL_TOKENIZER_FILE = "tokenizer.json";

        public static readonly BigInteger VERY_LARGE_INTEGER = (BigInteger)1e30;

        /// <summary>
        /// Get the tokenization file to use for this version of transformers.
        /// </summary>
        /// <param name="tokenization_files">tokenization_files (`list[str]`): The list of available configuration files.</param>
        /// <returns>The tokenization file to use.</returns>
        public static string get_fast_tokenizer_file(List<string> tokenization_files)
        {
            var tokenizer_files_map = new Dictionary<string, dynamic>();

            foreach (var file_name in tokenization_files)
            {
                var search = Regex.Match(file_name, _re_tokenizer_file);

                if (search.Success)
                {
                    var v = search.Groups[1].Value;
                    tokenizer_files_map[v] = file_name;
                }
            }

            var available_versions = tokenizer_files_map.Keys.OrderBy(item => item, StringComparison.OrdinalIgnoreCase.WithNaturalSort()).ToList();

            // Defaults to FULL_TOKENIZER_FILE and then try to look at some newer versions.
            var tokenizer_file = FULL_TOKENIZER_FILE;
            var transformers_version = Initor.VERSION;

            foreach (var v in available_versions)
            {
                if (string.Compare(v, transformers_version) <= 0) ////to do
                {
                    tokenizer_file = tokenizer_files_map[v];
                }
                else
                {
                    // No point going further since the versions are sorted.
                    break;
                }

            }

            return tokenizer_file;
        }

        public static dynamic flatten(List<dynamic> arr)
        {
            var res = new List<dynamic>();

            if (arr.Count > 0)
            {
                foreach (var sub_arr in arr)
                {
                    if (ObjectHelper.IsListOrTuple(arr[0]))
                    {
                        res.Add(flatten(sub_arr));
                    }
                    else
                    {
                        res.Add(sub_arr);
                    }
                }
            }

            return res;
        }
    }
}
