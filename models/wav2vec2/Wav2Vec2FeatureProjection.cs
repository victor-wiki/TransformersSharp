using TorchSharp.Modules;
using static TorchSharp.torch;

namespace TransformersSharp.models.wav2vec2
{
    public class Wav2Vec2FeatureProjection : nn.Module
    {
        public LayerNorm layer_norm;
        public Linear projection;
        public Dropout dropout;

        public Wav2Vec2FeatureProjection(Wav2Vec2Config config) : base(nameof(Wav2Vec2FeatureProjection))
        {
            this.layer_norm = nn.LayerNorm(config.conv_dim.LastOrDefault(), eps: config.layer_norm_eps);
            this.projection = nn.Linear(config.conv_dim.LastOrDefault(), config.hidden_size);
            this.dropout = nn.Dropout(config.feat_proj_dropout);
        }

        public (Tensor, Tensor) forward(Tensor hidden_states)
        {
            // non-projected hidden states are needed for quantization
            var norm_hidden_states = this.layer_norm.forward(hidden_states);

            hidden_states = this.projection.forward(norm_hidden_states);
            hidden_states = this.dropout.forward(hidden_states);

            return (hidden_states, norm_hidden_states);
        }
    }
}
