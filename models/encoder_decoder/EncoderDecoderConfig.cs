using TransformersSharp.configuration_utils;

namespace TransformersSharp.models.encoder_decoder
{
    public class EncoderDecoderConfig: PreTrainedConfig
    {
        public dynamic encoder { get; set; }
        public dynamic decoder { get; set; }

        public EncoderDecoderConfig(Dictionary<string,dynamic> kwargs):base(kwargs)
        {

        }
    }
}
