using PhonemizerSharp.backend.espeak;

namespace TransformersSharp.models.wav2vec2_phoneme
{
    public class tokenization_wav2vec2_phoneme
    {
        public static readonly Dictionary<string, string> VOCAB_FILES_NAMES = new Dictionary<string, string>()
        {
            { "vocab_file", "vocab.json" },
            { "tokenizer_config_file", "tokenizer_config.json" }
        };

        public static readonly Dictionary<string, Type> BACKENDS = new Dictionary<string, Type>() { { "espeak", typeof(EspeakBackend) }, { "festival", null } , { "espeak-mbrola", null } }; ////to do
    }
}
