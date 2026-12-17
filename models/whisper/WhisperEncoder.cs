using PyException.common;
using SharpUtility.Helper;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.Model;
using TransformersSharp.modeling_outputs;
using static TorchSharp.torch;

namespace TransformersSharp.models.whisper
{
    /// <summary>
    /// Transformer encoder consisting of *config.encoder_layers* this attention layers. Each layer is a
    /// [`WhisperEncoderLayer`].
    /// </summary>
    public class WhisperEncoder : WhisperPreTrainedModel
    {
        private bool _requires_grad = false;
        protected override Dictionary<string, dynamic> _can_record_outputs => new Dictionary<string, dynamic>()
        {
            {"hidden_states", typeof(WhisperEncoderLayer) },
            {"attentions", typeof(WhisperAttention) }
        };

        public override string[] input_modalities => ["audio"];
        public float dropout { get; set; }
        public float layerdrop { get; set; }
        public int num_mel_bins { get; set; }
        public int? padding_idx { get; set; }
        public int max_source_positions { get; set; }
        public float embed_scale { get; set; }
        public Conv1d conv1;
        public Conv1d conv2;
        public Embedding embed_positions;
        public LayerNorm layer_norm;
        public ModuleList<WhisperEncoderLayer> layers;
        public bool gradient_checkpointing { get; set; }

        public WhisperEncoder(WhisperConfig config, Dictionary<string, dynamic> kwargs = null) : base(config, kwargs:kwargs)
        {
            this.dropout = config.dropout;
            this.layerdrop = config.encoder_layerdrop;

            var embed_dim = config.d_model;
            this.num_mel_bins = config.num_mel_bins;
            this.padding_idx = config.pad_token_id;
            this.max_source_positions = config.max_source_positions;
            this.embed_scale = config.scale_embedding ? (float)Math.Sqrt(embed_dim) : 1.0f;

            this.conv1 = nn.Conv1d(this.num_mel_bins, embed_dim, kernel_size: 3, padding: 1);
            this.conv2 = nn.Conv1d(embed_dim, embed_dim, kernel_size: 3, stride: 2, padding: 1);

            this.embed_positions = nn.Embedding(this.max_source_positions, embed_dim);
            //this.embed_positions.requires_grad_(false); ////to do

            this.layers = nn.ModuleList(RangeHelper.GetRange(config.encoder_layers).Select(item => new WhisperEncoderLayer(config)).ToArray());
            this.layer_norm = nn.LayerNorm(config.d_model);

            this.gradient_checkpointing = false;

            this.registerComponents();

            //// Initialize weights and apply final processing; ////xxxx
            //bool prevent_post_init = kwargs != null && kwargs.get<bool>("prevent_post_init", false);

            //if (!prevent_post_init)
            //{
            //    bool no_tie_weights = kwargs != null && kwargs.get<bool>("no_tie_weights", false);

            //    this.post_init(no_tie_weights);
            //}
        }

        internal void _freeze_parameters()
        {
            foreach (var param in this.parameters())
            {
                param.requires_grad = false;
            }

            this._requires_grad = false;
        }

        public Conv1d get_input_embeddings()
        {
            return this.conv1;
        }

        public void set_input_embeddings(Conv1d value)
        {
            this.conv1 = value;
        }

        public override ModelOutput forward(ModelForwardInfo input)
        {
            torch.Tensor input_features = input.input_features;
            torch.Tensor attention_mask = input.attention_mask;
            Dictionary<string, dynamic> kwargs = input.kwargs;

            var expected_seq_length = (this.config as WhisperConfig).max_source_positions * this.conv1.stride[0] * this.conv2.stride[0];

            if(input_features.shape.LastOrDefault() != expected_seq_length)
            {
                throw new ValueError($"Whisper expects the mel input features to be of length {expected_seq_length}, but found {input_features.shape.LastOrDefault()}. Make sure to pad the input mel features to {expected_seq_length}.");
            }

            var inputs_embeds = nn.functional.gelu(this.conv1.forward(input_features));
            inputs_embeds = nn.functional.gelu(this.conv2.forward(inputs_embeds));

            inputs_embeds = inputs_embeds.permute(0, 2, 1);
            var all_positions = torch.arange(this.embed_positions.weight.shape.FirstOrDefault(), device: inputs_embeds.device);

            var hidden_states = inputs_embeds + this.embed_positions.forward(all_positions);
            hidden_states = nn.functional.dropout(hidden_states, p : this.dropout, training: this.training);

            int idx = 0;

            foreach(var encoder_layer in this.layers)
            {
                // add LayerDrop (see https://huggingface.co/papers/1909.11556 for description)
                var to_drop = false;

                if(this.training)
                {
                    var dropout_probability = torch.rand([]);

                    if((dropout_probability < this.layerdrop).item<bool>()) // skip the layer
                    {
                        to_drop = true;
                    }
                }

                if(!to_drop)
                {
                    hidden_states = encoder_layer.forward(hidden_states, null, kwargs: kwargs);
                }

                idx++;
            }

            hidden_states = this.layer_norm.forward(hidden_states);  

            return new BaseModelOutput() { last_hidden_state = hidden_states };
        }
    }
}
