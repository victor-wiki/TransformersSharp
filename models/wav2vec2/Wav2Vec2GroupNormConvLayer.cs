using TorchSharp.Modules;
using TransformersSharp.activations;
using TransformersSharp.modeling_layers;
using static TorchSharp.torch;

namespace TransformersSharp.models.wav2vec2
{
    public class Wav2Vec2GroupNormConvLayer : GradientCheckpointingLayer
    {
        public int in_conv_dim { get; set; }
        public int out_conv_dim { get; set; }
        public Conv1d conv;
        public dynamic activation { get; set; }
        public TorchSharp.Modules.GroupNorm layer_norm;

        public Wav2Vec2GroupNormConvLayer(Wav2Vec2Config config, int layer_id = 0)
        {
            this.in_conv_dim = layer_id > 0 ? config.conv_dim[layer_id - 1] : 1;
            this.out_conv_dim = config.conv_dim[layer_id];

            this.conv = nn.Conv1d(
                this.in_conv_dim,
                this.out_conv_dim,
                kernel_size: config.conv_kernel[layer_id],
                stride: config.conv_stride[layer_id],
                bias: config.conv_bias
            );

            this.activation = ActivationGlobal.get_activation(config.feat_extract_activation);
            this.layer_norm = nn.GroupNorm(num_groups: this.out_conv_dim, num_channels: this.out_conv_dim, affine: true);

            this.RegisterComponents();
        }

        public override Tensor forward(Tensor hidden_states)
        {
            hidden_states = this.conv.forward(hidden_states);
            hidden_states = this.layer_norm.forward(hidden_states);
            hidden_states = this.activation.forward(hidden_states);

            return hidden_states;
        }
    }
}
