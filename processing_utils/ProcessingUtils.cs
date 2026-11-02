namespace TransformersSharp.processing_utils
{
    public class ProcessingUtils
    {
        private static LazyAutoProcessorMapping _MODALITY_TO_AUTOPROCESSOR_MAPPING = null;

        public static LazyAutoProcessorMapping MODALITY_TO_AUTOPROCESSOR_MAPPING => _MODALITY_TO_AUTOPROCESSOR_MAPPING;

        static ProcessingUtils()
        {
            _MODALITY_TO_AUTOPROCESSOR_MAPPING = new LazyAutoProcessorMapping();
        }

        public static readonly Dictionary<string, dynamic> MODALITY_TO_BASE_CLASS_MAPPING = new Dictionary<string, dynamic>()
        {
            { "audio_tokenizer",("HiggsAudioV2TokenizerModel", "DacModel")},  //# TODO, @eustlb, to be replaced with PreTrainedAudioTokenizerBase
            { "audio_processor", "FeatureExtractionMixin" },
            { "tokenizer", ("PreTrainedTokenizerBase", "MistralCommonBackend" ) },
            { "feature_extractor", "FeatureExtractionMixin"},
            { "image_processor", "ImageProcessingMixin"},
            { "video_processor", "BaseVideoProcessor"},
        };
    }
}
