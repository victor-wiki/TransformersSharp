using PyException.common;
using SharpUtility.Helper;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.cache_utils;
using TransformersSharp.Model;
using TransformersSharp.modeling_outputs;
using TransformersSharp.output_capturing;
using static TorchSharp.torch;

namespace TransformersSharp.models.whisper
{
    /// <summary>
    /// ransformer decoder consisting of *config.decoder_layers* layers. Each layer is a [`WhisperDecoderLayer`]
    /// </summary>
    public class WhisperDecoder : WhisperPreTrainedModel
    {
        protected override Dictionary<string, dynamic> _can_record_outputs => new Dictionary<string, dynamic>() 
        {
            {"hidden_states", typeof(WhisperDecoderLayer) },
            {"attentions", new OutputRecorder(){ target_class = typeof(WhisperAttention), index=1, layer_name="self_attn" } },
            {"cross_attentions", new OutputRecorder() {target_class =typeof(WhisperAttention), index=1, layer_name="encoder_attn" } },
        };

        public override string main_input_name => "input_ids";
        public override string[] input_modalities => ["text"];
        public float dropout { get; set; }
        public float layerdrop { get; set; }
        public int? padding_idx { get; set; }
        public int max_target_positions { get; set; }
        public int max_source_positions { get; set; }
        public float embed_scale { get; set; }
        public Embedding embed_tokens;
        public WhisperPositionalEmbedding embed_positions;
        public ModuleList<WhisperDecoderLayer> layers;
        public LayerNorm layer_norm;
        public bool gradient_checkpointing { get; set; }

        public WhisperDecoder(WhisperConfig config, Dictionary<string, dynamic> kwargs = null) : base(config, kwargs: kwargs)
        {
            this.dropout = config.dropout;
            this.layerdrop = config.decoder_layerdrop;
            this.padding_idx = config.pad_token_id;
            this.max_target_positions = config.max_target_positions;
            this.max_source_positions = config.max_source_positions;
            this.embed_scale = config.scale_embedding ? (float)Math.Sqrt(config.d_model) : 1.0f;

            this.embed_tokens = nn.Embedding(config.vocab_size.Value, config.d_model, this.padding_idx);
            this.embed_positions = new WhisperPositionalEmbedding(this.max_target_positions, config.d_model); ////to do

            this.layers = nn.ModuleList(RangeHelper.GetRange(config.decoder_layers).Select(layer_idx => new WhisperDecoderLayer(config, layer_idx)).ToArray());
            this.layer_norm = nn.LayerNorm(config.d_model);

            this.gradient_checkpointing = false;

            this.registerComponents();

            //// Initialize weights and apply final processing ////xxxx
            //bool prevent_post_init = kwargs != null && kwargs.get<bool>("prevent_post_init", false);

            //if (!prevent_post_init)
            //{
            //    bool no_tie_weights = kwargs != null && kwargs.get<bool>("no_tie_weights", false);

            //    this.post_init(no_tie_weights);
            //}
        }

        public override ModelOutput forward(ModelForwardInfo input)
        {
            torch.Tensor input_ids = input.input_features;
            torch.Tensor attention_mask = input.attention_mask;
            torch.Tensor encoder_hidden_states = input.encoder_hidden_states;
            Cache past_key_values = input.past_key_values; 
            torch.Tensor inputs_embeds = input.decoder_inputs_embeds;
            torch.Tensor position_ids = input.decoder_position_ids;
            bool? use_cache = input.use_cache;
            Dictionary<string, dynamic> kwargs = input.kwargs;

            if ((input_ids is null) ^ (inputs_embeds is not null))
            {
                throw new ValueError("You cannot specify both decoder_input_ids and decoder_inputs_embeds at the same time");
            }

            if (inputs_embeds is null)
            {
                inputs_embeds = this.embed_tokens.forward(input_ids);
            }

            if (use_cache == true && past_key_values is null)
            {
                // Build a config that DynamicCache can use to pre-allocate the right number of layers.
                // DynamicCache(config=...) reads config.num_hidden_layers via get_text_config(decoder=True),
                // but WhisperConfig maps num_hidden_layers → encoder_layers (e.g. 32 for distil-whisper-large-v2
                // even though the decoder only has 2 layers). Pre-allocating 32 cache slots for a 2-layer
                // decoder wastes memory and, with crop(-n), causes crop() to iterate uninitialized layers
                // and crash. We deepcopy the config and override num_hidden_layers with decoder_layers so
                // DynamicCache allocates exactly the right number of slots.
                dynamic decoder_cache_config = ObjectHelper.Clone(this.config);
                decoder_cache_config.num_hidden_layers = (this.config as WhisperConfig).decoder_layers;

                past_key_values = encoder_hidden_states is not null || this.config.is_encoder_decoder ?
                    new EncoderDecoderCache(new List<dynamic>() { new DynamicCache(config: decoder_cache_config), new DynamicCache(config: decoder_cache_config) })
                    : new DynamicCache(config: decoder_cache_config);
            }
            else if (use_cache == true
                && encoder_hidden_states is not null
                && (past_key_values is DynamicCache)
                && !(past_key_values is EncoderDecoderCache)
                && past_key_values.get_seq_length() == 0
                )
            {
                // generate() (since PR #43679) pre-initializes the cache with DynamicCache based on
                // config.is_encoder_decoder. WhisperForCausalLM sets is_encoder_decoder=False, so
                // generate() creates a plain DynamicCache. But when encoder_hidden_states are present,
                // both this-attention and cross-attention write to the same layer_idx in DynamicCache,
                // overwriting each other. Convert the empty DynamicCache to EncoderDecoderCache here.
                // Use the same decoder_cache_config approach: override num_hidden_layers with decoder_layers
                // so only the actual decoder layers are pre-allocated.
                dynamic decoder_cache_config = ObjectHelper.Clone(this.config);
                decoder_cache_config.num_hidden_layers = (this.config as WhisperConfig).decoder_layers;
                past_key_values = new EncoderDecoderCache(new List<dynamic>() { new DynamicCache(config: decoder_cache_config), new DynamicCache(config: decoder_cache_config) });
            }

            var past_key_values_length = past_key_values is not null ? past_key_values.get_seq_length() : 0;

            if (position_ids is null)
            {
                position_ids = torch.arange(inputs_embeds.shape[1], device: inputs_embeds.device) + past_key_values_length;
                position_ids = position_ids.unsqueeze(0).repeat(inputs_embeds.shape[0], 1);
            }

            torch.Tensor positions = null;

            // embed positions
            if (input_ids is not null)
            {
                positions = this.embed_positions.forward(input_ids, past_key_values_length: past_key_values_length, position_ids: position_ids);
            }
            else
            {
                positions = this.embed_positions.forward(inputs_embeds, past_key_values_length: past_key_values_length, position_ids: position_ids);
            }

            var hidden_states = inputs_embeds + positions.to(inputs_embeds.device);
            hidden_states = nn.functional.dropout(hidden_states, p: this.dropout, training: this.training);

            var causal_mask = utils.masking_utils.create_causal_mask(config: this.config,
                inputs_embeds: inputs_embeds,
                attention_mask: attention_mask,
                past_key_values: past_key_values,
                position_ids: position_ids
            );

            int idx = 0;

            foreach (var decoder_layer in this.layers)
            {
                // add LayerDrop (see https://huggingface.co/papers/1909.11556 for description)
                if (this.training)
                {
                    var dropout_probability = torch.rand([]);

                    if ((dropout_probability < this.layerdrop).item<bool>())
                    {
                        continue;
                    }
                }

                hidden_states = decoder_layer.forward(
                   hidden_states,
                   causal_mask,
                   encoder_hidden_states,
                   encoder_attention_mask: null,
                   past_key_values: (use_cache == true ? past_key_values as EncoderDecoderCache : null),
                   use_cache: use_cache,
                   kwargs: kwargs);

                idx++;
            }

            hidden_states = this.layer_norm.forward(hidden_states);

            return new BaseModelOutputWithPastAndCrossAttentions() { last_hidden_state = hidden_states, past_key_values = past_key_values };
        }
    }
}
