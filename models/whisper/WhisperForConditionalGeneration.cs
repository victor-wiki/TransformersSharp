using NumSharp;
using SharpUtility.Extension;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.cache_utils;
using TransformersSharp.generation.utils;
using TransformersSharp.Model;
using TransformersSharp.modeling_outputs;
using TransformersSharp.utils;
using static TorchSharp.torch;

namespace TransformersSharp.models.whisper
{
    public class WhisperForConditionalGeneration : WhisperPreTrainedModel
    {
        protected override Dictionary<string, string> _tied_weights_keys { get; set; } = new Dictionary<string, string>() { { "proj_out.weight", "model.decoder.embed_tokens.weight" } };

        public override string base_model_prefix { get; set; } = "model";
        public override GenerationMixin generationMixin { get; set; }
        public WhisperModel model;
        public Linear proj_out;
        public int max_target_positions { get; set; }

        public WhisperForConditionalGeneration() : base() 
        { 
        }

        public WhisperForConditionalGeneration(WhisperConfig config, List<dynamic> args = null, Dictionary<string, dynamic> kwargs = null) : base(config, args, kwargs)
        {
            this.model = new WhisperModel(config, kwargs: kwargs);    
            this.generationMixin = new WhisperGenerationMixin(model, config);
            this.proj_out = nn.Linear(config.d_model, config.vocab_size.Value, hasBias: false);
            this.max_target_positions = config.max_target_positions;

            this.registerComponents();

            bool prevent_post_init = kwargs != null && kwargs.get<bool>("prevent_post_init", false);

            // Initialize weights and apply final processing
            if (!prevent_post_init)
            {
                bool no_tie_weights = kwargs != null && kwargs.get<bool>("no_tie_weights", false);

                this.post_init(no_tie_weights);
            }
        }

        public Dictionary<string, dynamic> prepare_inputs_for_generation(torch.Tensor input_ids, Cache past_key_values = null, torch.Tensor attention_mask = null, Dictionary<string, dynamic> kwargs = null)
        {
            // During Whisper longform generation with condition_on_prev_tokens=True, shorter sequences
            // in a batch are left-padded. Compute decoder_position_ids from decoder_attention_mask so
            // each item gets correct positions regardless of padding, before the base class processes it.
            var decoder_attention_mask = kwargs.get<torch.Tensor>("decoder_attention_mask");

            if (!kwargs.ContainsKey("decoder_position_ids") && decoder_attention_mask is not null)
            {
                var position_ids = decoder_attention_mask.@long().cumsum(-1) - 1;

                position_ids = position_ids.masked_fill(decoder_attention_mask == 0, 0);
                kwargs["decoder_position_ids"] = position_ids[TensorIndex.Ellipsis, ^(int)input_ids.shape[1], TensorIndex.Colon];
            }

            return this.generationMixin.prepare_inputs_for_generation(
                new typing.GenerativePreTrainedModel() { config = this.config, device = this.device, dtype = this.dtype },
                input_ids: input_ids, past_key_values: past_key_values, attention_mask: attention_mask, kwargs: new ModelOutput(kwargs.ToOrdered()));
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
            torch.Tensor labels = input.labels;
            bool? use_cache = input.use_cache;
            Dictionary<string, dynamic> kwargs = input.kwargs;

            if (labels is not null)
            {
                if(labels.shape[1] > this.max_target_positions)
                {
                    throw new ValueError($"Labels' sequence length {labels.shape[1]} cannot exceed the maximum allowed length of {this.max_target_positions} tokens.");
                }

                if(decoder_input_ids is null && decoder_inputs_embeds is null)
                {
                    decoder_input_ids = modeling_whisper.shift_tokens_right(labels, this.config.pad_token_id, (this.config as WhisperConfig).decoder_start_token_id);
                }
            }

            Delegate func = this.model.forward;
            generic.can_return_tuple(func);

            var forwardInfo = new ModelForwardInfo()
            {
                input_features = input_features,
                attention_mask = attention_mask,
                decoder_input_ids = decoder_input_ids,
                decoder_attention_mask = decoder_attention_mask,
                encoder_outputs = encoder_outputs,
                past_key_values = past_key_values,
                decoder_inputs_embeds = decoder_inputs_embeds,
                decoder_position_ids = decoder_position_ids,
                use_cache = use_cache,
                kwargs = kwargs
            };

            Seq2SeqModelOutput outputs = this.model.forward(forwardInfo) as Seq2SeqModelOutput;

            var lm_logits = this.proj_out.forward(outputs.last_hidden_state);
            dynamic loss = null;

            if(labels is not null)
            {
                var loss_fct = new CrossEntropyLoss();

                // move labels to correct device to enable PP
                labels = labels.to(lm_logits.device);
                loss = loss_fct.forward(lm_logits.view(-1, this.config.vocab_size.Value), labels.reshape(-1));
            }

            return new Seq2SeqLMOutput()
            {
                loss = loss,
                logits = lm_logits,
                past_key_values = outputs.past_key_values,
                decoder_hidden_states = outputs.decoder_hidden_states,
                decoder_attentions = outputs.decoder_attentions,
                cross_attentions = outputs.cross_attentions,
                encoder_last_hidden_state = outputs.encoder_last_hidden_state,
                encoder_hidden_states = outputs.encoder_hidden_states,
                encoder_attentions = outputs.encoder_attentions,
            };        
        }
    }
}
