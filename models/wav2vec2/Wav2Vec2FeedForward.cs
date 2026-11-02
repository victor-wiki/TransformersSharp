using TorchSharp.Modules;
using TransformersSharp.activations;
using static TorchSharp.torch;

namespace TransformersSharp.models.wav2vec2
{
    public class Wav2Vec2FeedForward : nn.Module
    {
        public Dropout intermediate_dropout;
        public Linear intermediate_dense;
        public dynamic intermediate_act_fn { get; set; }
        public Linear output_dense;
        public Dropout output_dropout;


        public Wav2Vec2FeedForward(Wav2Vec2Config config) : base(nameof(Wav2Vec2FeedForward))
        {
            this.intermediate_dropout = nn.Dropout(config.activation_dropout);
            this.intermediate_dense = nn.Linear(config.hidden_size, config.intermediate_size);

            if (config.hidden_act is string)
            {
                this.intermediate_act_fn = ActivationGlobal.get_activation(config.hidden_act);
            }
            else
            {
                this.intermediate_act_fn = config.hidden_act;
            }

            this.output_dense = nn.Linear(config.intermediate_size, config.hidden_size);
            this.output_dropout = nn.Dropout(config.hidden_dropout);
        }

        public Tensor forward(Tensor hidden_states)
        {
            hidden_states = this.intermediate_dense.forward(hidden_states);
            hidden_states = this.intermediate_act_fn.forward(hidden_states);
            hidden_states = this.intermediate_dropout.forward(hidden_states);

            hidden_states = this.output_dense.forward(hidden_states);
            hidden_states = this.output_dropout.forward(hidden_states);

            return hidden_states;
        }
    }
}
