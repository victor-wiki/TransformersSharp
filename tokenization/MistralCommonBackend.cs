using System.Numerics;
using TransformersSharp.tokenization_utils;

namespace TransformersSharp.tokenization
{
    public class MistralCommonBackend : PreTrainedTokenizerBase
    {
        public MistralCommonBackend(string tokenizer_path, string mode = "test",  BigInteger? model_max_length = null,
            string padding_side = "left", string truncation_side = "right", List<string> model_input_names = null,
            bool clean_up_tokenization_spaces = false,
            Dictionary<string, dynamic> kwargs = null) : base(kwargs)
        {
            model_max_length ??= tokenization_utils_base.VERY_LARGE_INTEGER;
        }
    }
}
