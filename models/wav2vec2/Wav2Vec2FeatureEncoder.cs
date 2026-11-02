using PyException.common;
using SharpUtility.Helper;
using TorchSharp.Modules;
using TransformersSharp.modeling_layers;
using static TorchSharp.torch;

namespace TransformersSharp.models.wav2vec2
{
    public class Wav2Vec2FeatureEncoder : nn.Module
    {
        private bool _requires_grad = false;
        public bool gradient_checkpointing { get; set; }
        public ModuleList<GradientCheckpointingLayer> conv_layers;

        public Wav2Vec2FeatureEncoder(Wav2Vec2Config config) : base(nameof(Wav2Vec2FeatureEncoder))
        {
            List<GradientCheckpointingLayer> conv_layers = new List<GradientCheckpointingLayer>();

            if (config.feat_extract_norm == "group")
            {
                conv_layers.Add(new Wav2Vec2GroupNormConvLayer(config, layer_id: 0));

                var layers = RangeHelper.GetRange(config.num_feat_extract_layers.Value - 1).Select(i => new Wav2Vec2NoLayerNormConvLayer(config, layer_id: i + 1));

                conv_layers.AddRange(layers);
            }
            else if (config.feat_extract_norm == "layer")
            {
                var layers = RangeHelper.GetRange(config.num_feat_extract_layers.Value).Select(i => new Wav2Vec2LayerNormConvLayer(config, layer_id: i));

                conv_layers.AddRange(layers);
            }
            else
            {
                throw new ValueError($"`config.feat_extract_norm` is {config.feat_extract_norm}, but has to be one of ['group', 'layer']");
            }

            this.conv_layers = nn.ModuleList<GradientCheckpointingLayer>(conv_layers.ToArray());
            this.gradient_checkpointing = false;
            this._requires_grad = true;

            this.RegisterComponents();
        }

        internal void _freeze_parameters()
        {
            foreach (var param in this.parameters())
            {
                param.requires_grad = false;
            }

            this._requires_grad = false;
        }

        public Tensor forward(Tensor input_values)
        {
            var hidden_states = input_values[TensorIndex.Colon, TensorIndex.None];

            // make sure hidden_states require grad for gradient_checkpointing
            if (this._requires_grad && this.training)
            {
                hidden_states.requires_grad = true;
            }

            foreach (var conv_layer in this.conv_layers)
            {
                conv_layer.call(hidden_states);

                hidden_states = conv_layer.forward(hidden_states);
            }

            return hidden_states;
        }
    }
}
