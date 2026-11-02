using NumSharp;
using SharpUtility.Helper;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace TransformersSharp.models.wav2vec2
{
    public class Wav2Vec2Adapter : nn.Module
    {
        public Linear proj;
        public LayerNorm proj_layer_norm;
        public float layerdrop { get; set; }
        public ModuleList<Wav2Vec2AdapterLayer> layers;

        public Wav2Vec2Adapter(Wav2Vec2Config config) : base(nameof(Wav2Vec2Adapter))
        {
            // feature dim might need to be down-projected
            if (config.output_hidden_size != config.hidden_size)
            {
                this.proj = nn.Linear(config.hidden_size, config.output_hidden_size.Value);
                this.proj_layer_norm = nn.LayerNorm(config.output_hidden_size.Value);
            }
            else
            {
                this.proj = null;
                this.proj_layer_norm = null;
            }

            this.layers = nn.ModuleList(RangeHelper.GetRange(config.num_adapter_layers).Select(_ => new Wav2Vec2AdapterLayer(config)).ToArray());
            this.layerdrop = config.layerdrop;
        }

        public Tensor forward(Tensor hidden_states)
        {
            // down project hidden_states if necessary
            if (this.proj is not null && this.proj_layer_norm is not null)
            {
                hidden_states = this.proj.forward(hidden_states);
                hidden_states = this.proj_layer_norm.forward(hidden_states);
            }

            hidden_states = hidden_states.transpose(1, 2);

            foreach (var layer in this.layers)
            {
                var layerdrop_prob = np.random.random();

                if (!this.training || (layerdrop_prob.item<float>() > this.layerdrop))
                {
                    hidden_states = layer.forword(hidden_states);
                }
            }

            hidden_states = hidden_states.transpose(1, 2);

            return hidden_states;
        }
    }
}
