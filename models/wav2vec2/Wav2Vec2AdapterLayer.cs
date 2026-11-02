using TorchSharp.Modules;
using static TorchSharp.torch;

namespace TransformersSharp.models.wav2vec2
{
    public class Wav2Vec2AdapterLayer : nn.Module
    {
        public Conv1d conv;

        public Wav2Vec2AdapterLayer(Wav2Vec2Config config) : base(nameof(Wav2Vec2AdapterLayer))
        {
            this.conv = nn.Conv1d(
                                   config.output_hidden_size.Value,
                                   2 * config.output_hidden_size.Value,
                                   config.adapter_kernel_size,
                                   stride: config.adapter_stride,
                                   padding: 1
                               );
        }

        public Tensor forword(Tensor hidden_states)
        {
            hidden_states = this.conv.forward(hidden_states);
            hidden_states = nn.functional.glu(hidden_states, dim: 1);

            return hidden_states;
        }
    }
}
