using static TorchSharp.torch;

namespace TransformersSharp.modeling_utils
{
    /// <summary>
    /// Class that additionally defines the behavior of any `audio_tokenizer` to be added.
    /// Characteristic for any of them:
    ///  1. Encode raw audio into discrete audio codebooks(with x channels)
    ///  2. Decode from discrete audio codebooks back to raw audio
    /// It is possible that they can decode in different ways given a different representation
    /// but they are forced to support 2.nonetheless, e.g.see `DAC`.
    /// </summary>
    public abstract class PreTrainedAudioTokenizerBase: PreTrainedModel
    {
        public PreTrainedAudioTokenizerBase() { }
        /// <summary>
        /// Encode raw audio retrieved from a respective `FeatureExtractor` into discrete audio codebooks (with x channels)
        /// </summary>
        /// <param name="input_values"></param>
        /// <param name="args"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public abstract dynamic encode(Tensor input_values, Dictionary<string, dynamic> args, Dictionary<string, dynamic> kwargs);

        /// <summary>
        /// Decode from discrete audio codebooks back to raw audio
        /// </summary>
        /// <param name="audio_codes"></param>
        /// <param name="args"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public abstract string decode(Tensor audio_codes, Dictionary<string, dynamic> args, Dictionary<string, dynamic> kwargs);
    }
}
