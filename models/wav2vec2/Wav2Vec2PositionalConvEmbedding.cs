using TorchSharp.Modules;
using TransformersSharp.activations;
using TransformersSharp.integrations;
using TransformersSharp.torch_utils;
using static TorchSharp.torch;

namespace TransformersSharp.models.wav2vec2
{
    public class Wav2Vec2PositionalConvEmbedding : nn.Module
    {
        public Conv1d conv;
        public Wav2Vec2SamePadLayer padding;
        public dynamic activation { get; set; }

        public Wav2Vec2PositionalConvEmbedding(Wav2Vec2Config config) : base(nameof(Wav2Vec2PositionalConvEmbedding))
        {
            var in_channels = config.hidden_size;
            var out_channels = config.hidden_size;
            var kernel_size = config.num_conv_pos_embeddings;
            var padding = (long)Math.Floor(config.num_conv_pos_embeddings / 2.0);
            var groups = config.num_conv_pos_embedding_groups;

            this.conv = nn.Conv1d(in_channels, out_channels, kernel_size: kernel_size, padding: padding, groups: groups);

            if (deepspeed.is_deepspeed_zero3_enabled())
            {
                ////to do
            }
            else
            {
                ParametrizedConv1d ext = new ParametrizedConv1d(in_channels, out_channels, kernel_size: kernel_size, padding: padding, groups: groups);

                this.conv = torch_utils.parametrizations.weight_norm(ext, name: "weight", dim: 2);
            }

            this.padding = new Wav2Vec2SamePadLayer(config.num_conv_pos_embeddings);
            this.activation = ActivationGlobal.get_activation(config.feat_extract_activation);
        }

        public Tensor forward(Tensor hidden_states)
        {
            hidden_states = hidden_states.transpose(1, 2);

            hidden_states = this.conv.forward(hidden_states);
            hidden_states = this.padding.forward(hidden_states);
            hidden_states = this.activation.forward(hidden_states);

            hidden_states = hidden_states.transpose(1, 2);

            return hidden_states;
        }
    }
}
