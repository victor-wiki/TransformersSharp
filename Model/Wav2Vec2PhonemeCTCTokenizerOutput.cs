using TransformersSharp.modeling_outputs;

namespace TransformersSharp.Model
{
    /// <summary>
    /// Output type of [` Wav2Vec2PhonemeCTCTokenizer`], with transcription.
    /// </summary>
    public class Wav2Vec2PhonemeCTCTokenizerOutput:ModelOutput
    {
        public dynamic text { get; set; }
        public dynamic char_offsets { get; set; }
    }
}
