using PyException.common;
using TransformersSharp.configuration_utils;

namespace TransformersSharp.models.wav2vec2
{
    public class Wav2Vec2Config : PreTrainedConfig
    {
        public override string model_type => "wav2vec2";
        public override long? vocab_size { get; set; } = 32;
        public override int hidden_size { get; set; } = 768;
        public override int num_hidden_layers { get; set; } = 12;
        public int num_attention_heads { get; set; } = 12;
        public int intermediate_size { get; set; } = 3072;
        public dynamic hidden_act { get; set; } = "gelu";
        public float hidden_dropout { get; set; } = 0.1f;
        public float activation_dropout { get; set; } = 0.1f;
        public float attention_dropout { get; set; } = 0.1f;
        public float feat_proj_dropout { get; set; } = 0.0f;
        public float feat_quantizer_dropout { get; set; } = 0.0f;
        public float final_dropout { get; set; } = 0.1f;
        public float layerdrop { get; set; } = 0.1f;
        public float initializer_range { get; set; } = 0.02f;
        public float layer_norm_eps { get; set; } = 1e-5f;
        public string feat_extract_norm { get; set; } = "group";
        public string feat_extract_activation { get; set; } = "gelu";
        public List<int> conv_dim { get; set; } = [512, 512, 512, 512, 512, 512, 512];
        public List<int> conv_stride { get; set; } = [5, 2, 2, 2, 2, 2, 2];
        public List<int> conv_kernel { get; set; } = [10, 3, 3, 3, 3, 2, 2];
        public bool conv_bias { get; set; }
        public int num_conv_pos_embeddings { get; set; } = 128;
        public int num_conv_pos_embedding_groups { get; set; } = 16;
        public bool do_stable_layer_norm { get; set; }
        public bool apply_spec_augment { get; set; } = true;
        public override float mask_time_prob { get; set; } = 0.05f;
        public int mask_time_length { get; set; } = 10;
        public int mask_time_min_masks { get; set; } = 2;
        public float mask_feature_prob { get; set; } = 0.0f;
        public int mask_feature_length { get; set; } = 10;
        public int mask_feature_min_masks { get; set; } = 0;
        public int num_codevectors_per_group { get; set; } = 320;
        public int num_codevector_groups { get; set; } = 2;
        public float contrastive_logits_temperature { get; set; } = 0.1f;
        public int num_negatives { get; set; } = 100;
        public int codevector_dim { get; set; } = 256;
        public int proj_codevector_dim { get; set; } = 256;
        public float diversity_loss_weight { get; set; } = 0.1f;
        public string ctc_loss_reduction { get; set; } = "sum";
        public bool ctc_zero_infinity { get; set; }       
        public int classifier_proj_size { get; set; } = 256;
        public List<int> tdnn_dim { get; set; } = [512, 512, 512, 512, 1500];
        public List<int> tdnn_kernel { get; set; } = [5, 3, 3, 1, 1];
        public List<int> tdnn_dilation { get; set; } = [1, 2, 3, 1, 1];
        public int xvector_output_dim { get; set; } = 512;
        public override int? pad_token_id { get; set; } = 0;
        public override int? bos_token_id { get; set; } = 1;
        public override int? eos_token_id { get; set; } = 2;
        public bool add_adapter { get; set; }
        public int adapter_kernel_size { get; set; } = 3;
        public int adapter_stride { get; set; } = 2;
        public int num_adapter_layers { get; set; } = 3;
        public long? output_hidden_size { get; set; }
        public int? adapter_attn_dim { get; set; }
        public int? num_feat_extract_layers { get; set; }

        public Wav2Vec2Config(Dictionary<string, dynamic> kwargs = null) : base(kwargs)
        {
            this.PostInit(kwargs);
        }

        public override void PostInit(Dictionary<string, dynamic> kwargs)
        {
            this.num_feat_extract_layers = this.conv_dim.Count;
            this.output_hidden_size = this.output_hidden_size ?? this.hidden_size;

            base.PostInit(kwargs);

            this.validate_architecture();
        }

        /// <summary>
        /// Part of `@strict`-powered validation. Validates the architecture of the config.
        /// </summary>
        public void validate_architecture()
        {
            if((this.conv_stride.Count != this.num_feat_extract_layers)
            ||(this.conv_kernel.Count != this.num_feat_extract_layers)
            ||(this.conv_dim.Count != this.num_feat_extract_layers))
            {
                throw new ValueError("Configuration for convolutional layers is incorrect. It is required that `len(config.conv_dim)` ==" +
                    " `len(config.conv_stride)` == `len(config.conv_kernel)`, but is `len(config.conv_dim) =" +
                    $" {this.conv_dim.Count}`, `len(config.conv_stride) = {this.conv_stride.Count}`," +
                    $" `len(config.conv_kernel) = {this.conv_kernel.Count}`.");
            }
        }
    }
}

