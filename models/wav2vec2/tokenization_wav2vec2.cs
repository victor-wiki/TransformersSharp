namespace TransformersSharp.models.wav2vec2
{
    public class tokenization_wav2vec2
    {
        public static readonly Dictionary<string, string> VOCAB_FILES_NAMES = new Dictionary<string, string>()
        {
            { "vocab_file", "vocab.json" },
            { "tokenizer_config_file", "tokenizer_config.json" }
        };
    }
}
