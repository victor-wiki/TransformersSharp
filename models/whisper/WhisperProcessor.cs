using TorchSharp.Modules;
using TransformersSharp.feature_extraction_utils;
using TransformersSharp.processing_utils;
using TransformersSharp.tokenization_utils;

namespace TransformersSharp.models.whisper
{
    public class WhisperProcessor : ProcessorMixin
    {
        public WhisperProcessor(FeatureExtractionMixin feature_extractor, PreTrainedTokenizer tokenizer, Dictionary<string, dynamic> kwargs = null) : base(args: new List<dynamic>() { feature_extractor, tokenizer }, kwargs: kwargs)
        {
        }

        public List<int> get_decoder_prompt_ids(string task = null, string language = null, bool no_timestamps = true)
        {
            //return this.tokenizer.get_decoder_prompt_ids(task: task, language: language, no_timestamps: no_timestamps);////to do
            return null;
        }
    }
}
