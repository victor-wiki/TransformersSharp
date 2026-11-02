using TorchSharp.Modules;
using static TorchSharp.torch;

namespace TransformersSharp.models.wav2vec2
{
    /// <summary>
    /// Implements adapter modules directly with 3D tensor weight as parameters and without using ModuleList to speed
    /// up training throughput.
    /// </summary>
    public class Wav2Vec2AttnAdapterLayer : nn.Module
    {
        public int? input_dim { get; set; }
        public int hidden_dim { get; set; }
        public LayerNorm norm;
        public Linear linear_1;
        public Linear linear_2;
        public ReLU act_fn;

        public Wav2Vec2AttnAdapterLayer(Wav2Vec2Config config) : base(nameof(Wav2Vec2AttnAdapterLayer))
        {
            this.input_dim = config.adapter_attn_dim;
            this.hidden_dim = config.hidden_size;

            this.norm = nn.LayerNorm(this.hidden_dim);
            this.linear_1 = nn.Linear(this.hidden_dim, this.input_dim.Value);
            this.act_fn = nn.ReLU();
            this.linear_2 = nn.Linear(this.input_dim.Value, this.hidden_dim);
        }

        public Tensor forward(Tensor hidden_states)
        {
            hidden_states = this.norm.forward(hidden_states);

            hidden_states = this.linear_1.forward(hidden_states);
            hidden_states = this.act_fn.forward(hidden_states);
            hidden_states = this.linear_2.forward(hidden_states);

            return hidden_states;
        }
    }
}
