using SharpUtility.Extension;
using TorchSharp;
using TransformersSharp.cache_utils;
using TransformersSharp.models.whisper;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// This processor can be used to detect silence when using Whisper. It should take as input unprocessed logits
    /// to follow the original implementation
    /// </summary>
    public class WhisperNoSpeechDetection : LogitsProcessor
    {
        private List<float> _no_speech_prob = null;
        private Dictionary<string, dynamic> _inputs = null;

        public int no_speech_token { get; set; }
        public long? start_of_trans_offset { get; set; }
        public long? begin_index { get; set; }
        public bool is_scores_logprobs { get; set; }
        public WhisperGenerationMixin model { get; set; }
        public Dictionary<string, dynamic> inputs
        {
            get => this._inputs;
            set
            {
                // prepare other inputs
                this._inputs = new Dictionary<string, dynamic>();
                var result = this.model.prepare_inputs_for_generation(new typing.GenerativePreTrainedModel(), ////to do
                                        input_ids: value.get<torch.Tensor>("input_ids"),
                                        past_key_values: value.get<Cache>("past_key_values"),
                                        attention_mask:value.get<torch.Tensor>("attention_mask")
                                       );

                this._inputs.update(result);
                this._inputs.update(value);
                
                this._inputs["input_features"] = this._inputs.pop("inputs");

                // Whisper encoder-decoder does not accept the input_ids as input
                var methodInfo = this.model.GetType().GetMethods().FirstOrDefault(item => item.Name == "forward");

                if(methodInfo!= null && methodInfo.GetParameters().Any(item=>item.Name == "input_ids"))
                {
                    this._inputs.pop("input_ids", null);
                }
            }
        }

        public WhisperNoSpeechDetection(int no_speech_token, long? begin_index, bool scores_is_logprobs = false)
        {
            this.no_speech_token = no_speech_token;

            // offset between <start-of-transcription> token, <SOT>, in paper and first generated token
            // is equal to the position of the first generated token index
            this.start_of_trans_offset = begin_index;

            // `this.begin_index` is a running value that is changed on the fly
            this.begin_index = begin_index;
            this._no_speech_prob = [0.0f];
            this.is_scores_logprobs = scores_is_logprobs;

            // overwritten dynamically via set_model()
            this.model = null;
            this.inputs = null;
        }
    }
}
