using TorchSharp;
using TorchSharp.Modules;
using TorchSharpUtility.Helper;
using TransformersSharp.cache_utils;
using TransformersSharp.Extension;
using TransformersSharp.Model;
using TransformersSharp.modeling_outputs;
using static TorchSharp.torch;

namespace TransformersSharp.models.whisper
{
    public class WhisperModel : WhisperPreTrainedModel
    {
        public WhisperEncoder encoder;
        public WhisperDecoder decoder;

        public WhisperModel(WhisperConfig config, Dictionary<string, dynamic> kwargs = null) : base(config, kwargs: kwargs)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            kwargs["no_tie_weights"] = true;

            this.encoder = new WhisperEncoder(config, kwargs: kwargs);
            this.decoder = new WhisperDecoder(config, kwargs: kwargs);

            //// Initialize weights and apply final processing ////xxxx
            //bool prevent_post_init = kwargs != null && kwargs.get<bool>("prevent_post_init", false);

            //if (!prevent_post_init)
            //{
            //    bool no_tie_weights = kwargs != null && kwargs.get<bool>("no_tie_weights", false);

            //    this.post_init(no_tie_weights);
            //}            
        }

        public Embedding get_input_embeddings()
        {
            return this.decoder.embed_tokens;
        }

        public void set_input_embeddings(Embedding value)
        {
            this.decoder.embed_tokens = value;
        }

        /// <summary>
        /// Calling this function will disable the gradient computation for the Whisper encoder so that its parameters will
        /// not be updated during training.
        /// </summary>
        public void freeze_encoder()
        {
            this.encoder._freeze_parameters();
        }

        /// <summary>
        /// Masks extracted features along time axis and/or along feature axis according to
        /// [SpecAugment](https://huggingface.co/papers/1904.08779).
        /// </summary>
        /// <param name="input_features"></param>
        /// <param name="attention_mask"></param>
        private torch.Tensor _mask_input_features(torch.Tensor input_features, torch.Tensor attention_mask = null)
        {
            // `config.apply_spec_augment` can set masking to False
            if (!config.getattr<bool>("apply_spec_augment", true))
            {
                return input_features;
            }

            // generate indices & apply SpecAugment along time axis
            var size = input_features.size();
            var batch_size = size[0];
            var hidden_size = size[1];
            var sequence_length = size[2];

            var whisperConfig = this.config as WhisperConfig;

            if (this.config.mask_time_prob > 0 && this.training)
            {
                // generate indices & apply SpecAugment along time axis
                var mask_time_indices = modeling_whisper._compute_mask_indices([batch_size, sequence_length],
                    mask_prob: this.config.mask_time_prob,
                    mask_length: whisperConfig.mask_time_length,
                    attention_mask: attention_mask,
                    min_masks: whisperConfig.mask_time_min_masks
                );

                var mask_time_indices_tensor = torch.tensor(TorchHelper.GetFloatArray(mask_time_indices.tolist()), device: input_features.device, dtype: torch.@bool);
                mask_time_indices_tensor = mask_time_indices_tensor[TensorIndex.Colon, TensorIndex.None].expand(-1, hidden_size, -1);
                input_features[mask_time_indices_tensor] = 0;
            }

            if (whisperConfig.mask_feature_prob > 0 && this.training)
            {
                // generate indices & apply SpecAugment along feature axis
                var mask_feature_indices = modeling_whisper._compute_mask_indices([batch_size, hidden_size],
                     mask_prob: whisperConfig.mask_feature_prob,
                     mask_length: whisperConfig.mask_feature_length,
                     min_masks: whisperConfig.mask_feature_min_masks
                );

                var mask_feature_indices_tensor = torch.tensor(TorchHelper.GetFloatArray(mask_feature_indices.tolist()), device: input_features.device, dtype: torch.@bool);
                input_features[mask_feature_indices_tensor] = 0;
            }

            return input_features;
        }

        public override ModelOutput forward(ModelForwardInfo input)
        {
            torch.Tensor input_features = input.input_features;
            torch.Tensor attention_mask = input.attention_mask;
            torch.Tensor decoder_input_ids = input.decoder_input_ids;
            torch.Tensor decoder_attention_mask = input.decoder_attention_mask;
            dynamic encoder_outputs = input.encoder_outputs;
            Cache past_key_values = input.past_key_values;
            torch.Tensor decoder_inputs_embeds = input.decoder_inputs_embeds;
            torch.Tensor decoder_position_ids = input.decoder_position_ids;
            bool? use_cache = input.use_cache;
            Dictionary<string, dynamic> kwargs = input.kwargs;

            if (encoder_outputs is null)
            {
                input_features = this._mask_input_features(input_features, attention_mask: attention_mask);

                encoder_outputs = this.encoder.forward(new ModelForwardInfo() { input_features = input_features, kwargs = kwargs });
            }
            else if (!(encoder_outputs is BaseModelOutput)) ////to do
            {
                //encoder_outputs = new BaseModelOutput()
                //{
                //    last_hidden_state = encoder_outputs[0],
                //    hidden_states = encoder_outputs.shape[0] > 1 ? new List<torch.Tensor>() { encoder_outputs[1] } : null,
                //    attentions = encoder_outputs.shape[0] > 2 ? new List<torch.Tensor>() { encoder_outputs[2] } : null,
                //};
            }

            var forwardInfo = new ModelForwardInfo()
            {
                input_features = decoder_input_ids,
                attention_mask = decoder_attention_mask,
                encoder_hidden_states = encoder_outputs.last_hidden_state,
                past_key_values = past_key_values,
                decoder_inputs_embeds = decoder_inputs_embeds,
                decoder_position_ids = decoder_position_ids,
                use_cache = use_cache,
                kwargs = kwargs
            };

            // decoder outputs consists of (dec_features, past_key_values, dec_hidden, dec_attn)
            BaseModelOutputWithPastAndCrossAttentions decoder_outputs = this.decoder.forward(forwardInfo) as BaseModelOutputWithPastAndCrossAttentions;

            return new Seq2SeqModelOutput()
            {
                last_hidden_state = decoder_outputs.last_hidden_state,
                past_key_values = decoder_outputs.past_key_values as EncoderDecoderCache,
                decoder_hidden_states = decoder_outputs.hidden_states,
                decoder_attentions = decoder_outputs.attentions,
                cross_attentions = decoder_outputs.cross_attentions,
                encoder_last_hidden_state = encoder_outputs.last_hidden_state, //// to do
                encoder_hidden_states = encoder_outputs.hidden_states,
                encoder_attentions = encoder_outputs.attentions
            };
        }
    }
}
