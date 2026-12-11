using TransformersSharp.Extension;
using TransformersSharp.generation.configuration_utils;
using TransformersSharp.models.whisper;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] that modifies the logits for the generation of timestamps in the transcription. When the input
    /// tokens are at a specific threshold, the processor sets the scores to negative infinity.The processor makes sure
    /// that timestamp tokens appear in pairs, by masking out the logits that would break this pairing pattern. This is
    /// done to maintain the consistency and structure of generated timestamps. It also ensures that when the predicted
    /// probability of sampling any of the timestamp token is greater than any individual non-timestamp token, those
    /// non-timestamp logits are set to negative infinity.This is done to ensure the generation of timestamps over other
    /// potential tokens.
    /// 
    /// See [the paper](https://huggingface.co/papers/2212.04356) for more information.
    /// </summary>
    public class WhisperTimeStampLogitsProcessor : LogitsProcessor
    {
        private bool _detect_timestamp_from_logprob = false;

        public long no_timestamps_token_id { get; set; }
        public long timestamp_begin { get; set; } = 0;
        public long? eos_token_id { get; set; }
        public long? begin_index { get; set; }
        public long? max_initial_timestamp_index { get; set; }

        public WhisperTimeStampLogitsProcessor(GenerationConfig generate_config, long? begin_index = null, bool? _detect_timestamp_from_logprob = null)
        {
            var whisper_generate_config = new WhisperGenerationConfigLike();

            this.no_timestamps_token_id = whisper_generate_config.no_timestamps_token_id;
            this.timestamp_begin = whisper_generate_config.no_timestamps_token_id + 1;
            this.eos_token_id = generate_config.eos_token_id ?? generate_config.bos_token_id;

            // this variable is mostly just used for testing
            this._detect_timestamp_from_logprob = _detect_timestamp_from_logprob ?? generate_config.getattr<bool>("_detect_timestamp_from_logprob", true);

            this.begin_index = begin_index;

            if (begin_index is null)
            {
                throw new ValueError("`forced_decoder_ids` is deprecated in favor of `task` and `language` and, as such, `begin_index` " +
                                    "must be provided to `WhisperTimeStampLogitsProcessor`. The previous default value of `begin_index` " +
                                    "was `len(generate_config.forced_decoder_ids)`");
            }

            this.max_initial_timestamp_index = generate_config.getattr<long?>("max_initial_timestamp_index", null);

            // TODO(Patrick): Make sure that official models have max_initial_timestamp_index set to 50
            // this.max_initial_timestamp_index = 50
        }
    }
}
