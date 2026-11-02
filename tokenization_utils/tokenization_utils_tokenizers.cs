namespace TransformersSharp.tokenization_utils
{
    public class tokenization_utils_tokenizers
    {
        // Fast tokenizers (provided by HuggingFace tokenizer's library) can be saved in a single file
        public const string TOKENIZER_FILE = "tokenizer.json";
        public const string SPECIAL_TOKENS_MAP_FILE = "special_tokens_map.json";
        public const string TOKENIZER_CONFIG_FILE = "tokenizer_config.json";
        public const string TIKTOKEN_VOCAB_FILE = "tokenizer.model";

        // Some repos use a tiktoken-style tokenizer with an obvious name
        public const string TIKTOKEN_LEGACY_NAME = "tiktoken.model";

        public static Dictionary<string, string> VOCAB_FILES_NAMES => new Dictionary<string, string> { { "tokenizer_file", TOKENIZER_FILE }, { "vocab_file", TIKTOKEN_VOCAB_FILE } };
    }
}
