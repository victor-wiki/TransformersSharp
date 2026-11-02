using TransformersSharp.modeling_outputs;

namespace TransformersSharp.Model
{
    /// <summary>
    /// Output type of [` Wav2Vec2CTCTokenizer`], with transcription.
    /// </summary>
    public class Wav2Vec2CTCTokenizerOutput : ModelOutput
    {
        public string text { get; set; }
        public List<Dictionary<string, dynamic>> char_offsets { get; set; }
        public List<Dictionary<string, dynamic>> word_offsets { get; set; }
    }
}
