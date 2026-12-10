using SharpUtility.Extension;
using TransformersSharp.configuration_utils;

namespace TransformersSharp.models.auto
{
    public class feature_extraction_auto
    {
        public static LazyAutoMapping _FEATURE_EXTRACTOR_MAPPING = null;

        static feature_extraction_auto()
        {
            auto_mappings.SPECIAL_MODEL_TYPE_TO_MODULE_NAME.update(new OrderedDictionary<string, string>() { { "gpt-sw3", "GPT2Config" } });

            auto_mappings.FEATURE_EXTRACTOR_MAPPING_NAMES.update(MISSING_FEATURE_EXTRACTOR_MAPPING_NAMES);

            _FEATURE_EXTRACTOR_MAPPING = new LazyAutoMapping(auto_mappings.CONFIG_MAPPING_NAMES, auto_mappings.FEATURE_EXTRACTOR_MAPPING_NAMES);
        }

        public static LazyAutoMapping FEATURE_EXTRACTOR_MAPPING => _FEATURE_EXTRACTOR_MAPPING;

        public static OrderedDictionary<string, dynamic> MISSING_FEATURE_EXTRACTOR_MAPPING_NAMES = new OrderedDictionary<string, dynamic>()
       {
        {"audioflamingo3", "WhisperFeatureExtractor"},
        {"canary", "ParakeetFeatureExtractor"},
        {"csm", "EncodecFeatureExtractor"},
        {"data2vec-audio", "Wav2Vec2FeatureExtractor"},
        {"glmasr", "WhisperFeatureExtractor"},
        {"granite_speech5_ctc", "GraniteSpeech5FeatureExtractor"},
        {"granite_speech5_encoder", "GraniteSpeech5FeatureExtractor"},
        {"granite_speech_plus", "GraniteSpeechFeatureExtractor"},
        {"higgs_audio_v2_tokenizer", "DacFeatureExtractor"},
        {"hubert", "Wav2Vec2FeatureExtractor"},
        {"inkling_mm_model", "InklingFeatureExtractor"},
        {"lasr_ctc", "LasrFeatureExtractor"},
        {"lasr_encoder", "LasrFeatureExtractor"},
        {"mimi", "EncodecFeatureExtractor"},
        {"moonshine", "Wav2Vec2FeatureExtractor"},
        {"moshi", "EncodecFeatureExtractor"},
        {"musicgen", "EncodecFeatureExtractor"},
        {"nemotron3_5_asr", "NemotronAsrStreamingFeatureExtractor"},
        {"nemotron_asr_streaming_encoder", "NemotronAsrStreamingFeatureExtractor"},
        {"parakeet_ctc", "ParakeetFeatureExtractor"},
        {"parakeet_encoder", "ParakeetFeatureExtractor"},
        {"parakeet_rnnt", "ParakeetFeatureExtractor"},
        {"parakeet_tdt", "ParakeetFeatureExtractor"},
        {"pe_audio_video", "PeAudioFeatureExtractor"},
        {"qwen2_5_omni", "WhisperFeatureExtractor"},
        {"qwen2_audio", "WhisperFeatureExtractor"},
        {"qwen3_omni_moe", "WhisperFeatureExtractor"},
        {"seamless_m4t_v2", "SeamlessM4TFeatureExtractor"},
        {"sew", "Wav2Vec2FeatureExtractor"},
        {"sew-d", "Wav2Vec2FeatureExtractor"},
        {"unispeech", "Wav2Vec2FeatureExtractor"},
        {"unispeech-sat", "Wav2Vec2FeatureExtractor"},
        {"vibevoice", "VibeVoiceAcousticTokenizerFeatureExtractor"},
        {"vibevoice_asr", "VibeVoiceAcousticTokenizerFeatureExtractor"},
        {"voxtral", "WhisperFeatureExtractor"},
        {"wav2vec2-bert", "Wav2Vec2FeatureExtractor"},
        {"wav2vec2-conformer", "Wav2Vec2FeatureExtractor"},
        {"wavlm", "Wav2Vec2FeatureExtractor"},
        {"xcodec", "DacFeatureExtractor"},
    };

        public static Type feature_extractor_class_from_name(string class_name)
        {
            foreach (var kv in auto_mappings.FEATURE_EXTRACTOR_MAPPING_NAMES)
            {
                var module_name = kv.Key;
                var extractors = kv.Value;

                if (extractors.Contains(class_name))
                {
                    module_name = ConfigurationUtils.model_type_to_module_name(module_name);

                    try
                    {
                        var module = $"{Initor.ROOT_NAMESPACE}.models.{module_name}.{class_name}";

                        return Type.GetType(module);
                    }
                    catch (Exception ex)
                    {
                        continue;
                    }
                }
            }

            foreach (var extractor in FEATURE_EXTRACTOR_MAPPING.extra_content.Values)
            {
                return Type.GetType(extractor);
            }

            return null;
        }
    }
}
