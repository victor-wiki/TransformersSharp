using TorchSharp.Modules;
using TransformersSharp.modeling_layers;
using static TorchSharp.torch;

namespace TransformersSharp.models.wav2vec2
{
    public class Wav2Vec2EncoderLayer : GradientCheckpointingLayer
    {
        public Wav2Vec2Attention attention;
        public Dropout dropout;
        public LayerNorm layer_norm;
        public Wav2Vec2FeedForward feed_forward;
        public LayerNorm final_layer_norm;

        public Wav2Vec2EncoderLayer(Wav2Vec2Config config)
        {
            this.attention = new Wav2Vec2Attention(
                                embed_dim: config.hidden_size,
                                num_heads: config.num_attention_heads,
                                dropout: config.attention_dropout,
                                is_decoder: false,
                                config: config
                            );

            this.dropout = nn.Dropout(config.hidden_dropout);
            this.layer_norm = nn.LayerNorm(config.hidden_size, eps: config.layer_norm_eps);
            this.feed_forward = new Wav2Vec2FeedForward(config);
            this.final_layer_norm = nn.LayerNorm(config.hidden_size, eps: config.layer_norm_eps);
        }

        public Tensor forward(Tensor hidden_states, Tensor attention_mask = null, Dictionary<string, dynamic> kwargs = null)
        {
            var attn_residual = hidden_states;

            hidden_states = this.attention.forward(hidden_states, attention_mask: attention_mask, kwargs: kwargs).Item1;
            hidden_states = this.dropout.forward(hidden_states);
            hidden_states = attn_residual + hidden_states;

            hidden_states = this.layer_norm.forward(hidden_states);
            hidden_states = hidden_states + this.feed_forward.forward(hidden_states);
            hidden_states = this.final_layer_norm.forward(hidden_states);

            return hidden_states;
        }
    }
}
