using TransformersSharp.generation.configuration_utils;

namespace TransformersSharp.models.whisper
{
    public class WhisperGenerationConfigLike:GenerationConfig
    {
        public int no_timestamps_token_id { get; set; }
    }
}
