using SharpUtility.Helper;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.distributed;
using TransformersSharp.integrations;
using TransformersSharp.modeling_outputs;
using static TorchSharp.torch;

namespace TransformersSharp.models.wav2vec2
{
    public class Wav2Vec2EncoderStableLayerNorm : nn.Module
    {
        public Wav2Vec2Config config { get; set; }
        public Wav2Vec2PositionalConvEmbedding pos_conv_embed;
        public LayerNorm layer_norm;
        public Dropout dropout;
        public bool gradient_checkpointing { get; set; }
        public ModuleList<Wav2Vec2EncoderLayerStableLayerNorm> layers;

        public Wav2Vec2EncoderStableLayerNorm(Wav2Vec2Config config) : base(nameof(Wav2Vec2EncoderStableLayerNorm))
        {
            this.config = config;
            this.pos_conv_embed = new Wav2Vec2PositionalConvEmbedding(config);
            this.layer_norm = nn.LayerNorm(config.hidden_size, eps: config.layer_norm_eps);
            this.dropout = nn.Dropout(config.hidden_dropout);
            this.layers = nn.ModuleList(RangeHelper.GetRange(config.num_hidden_layers).Select(_ => new Wav2Vec2EncoderLayerStableLayerNorm(config)).ToArray());
            this.gradient_checkpointing = false;
        }

        public BaseModelOutput forward(Tensor hidden_states, Tensor attention_mask = null, Dictionary<string, dynamic> kwargs = null)
        {
            if (attention_mask is not null)
            {
                // make sure padded tokens output 0
                var expand_attention_mask = attention_mask.unsqueeze(-1).repeat(1, 1, hidden_states.shape[2]);
                hidden_states[~expand_attention_mask] = 0;

                attention_mask = utils.masking_utils.create_bidirectional_mask(
                                  config: this.config,
                                  inputs_embeds: hidden_states,
                                  attention_mask: attention_mask
                              );
            }

            var position_embeddings = this.pos_conv_embed.forward(hidden_states);
            hidden_states = hidden_states + position_embeddings;
            hidden_states = this.dropout.forward(hidden_states);

            var synced_gpus = deepspeed.is_deepspeed_zero3_enabled() || fsdp.is_fsdp_managed_module(this);

            foreach (var layer in this.layers)
            {
                // add LayerDrop (see https://huggingface.co/papers/1909.11556 for description)
                var dropout_probability = torch.rand([]);

                var skip_the_layer = this.training && dropout_probability.item<float>() < this.config.layerdrop;

                if (!skip_the_layer || synced_gpus)
                {
                    // under fsdp or deepspeed zero3 all gpus must run in sync
                    // XXX: could optimize this like synced_gpus in generate_utils but not sure if it's worth the code complication
                    hidden_states = layer.forward(hidden_states, attention_mask: attention_mask, kwargs);
                }
            }

            hidden_states = this.layer_norm.forward(hidden_states);

            return new BaseModelOutput() { last_hidden_state = hidden_states };
        }
    }
}
