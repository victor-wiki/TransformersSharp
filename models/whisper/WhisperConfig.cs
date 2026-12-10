using System;
using System.Collections.Generic;
using System.Text;
using TransformersSharp.configuration_utils;
using TransformersSharp.tokenization;
using static Tensorboard.CostGraphDef.Types;

namespace TransformersSharp.models.whisper
{
    public class WhisperConfig : PreTrainedConfig
    {
        public override string model_type => "whisper";
        public override List<string> keys_to_ignore_at_inference { get; set; } = ["past_key_values"];
        public override Dictionary<string, string> attribute_map { get; set; } = new Dictionary<string, string>()
        {
            {"num_key_value_heads", "encoder_attention_heads" },
            {"num_attention_heads", "encoder_attention_heads" },
            {"hidden_size", "d_model" },
            {"num_hidden_layers", "encoder_layers" }
        };

        public override long? vocab_size { get; set; } = 51865;
        public int num_mel_bins { get; set; } = 80;
        public int encoder_layers { get; set; } = 4;
        public int encoder_attention_heads { get; set; } = 6;
        public int decoder_layers { get; set; } = 4;
        public int decoder_attention_heads { get; set; } = 6;
        public int decoder_ffn_dim { get; set; } = 1536;
        public int encoder_ffn_dim { get; set; } = 1536;
        public float encoder_layerdrop { get; set; }
        public float decoder_layerdrop { get; set; }
        public int decoder_start_token_id { get; set; } = 50257;
        public bool use_cache { get; set; } = true;
        public override bool is_encoder_decoder { get; set; } = true;
        public string activation_function { get; set; } = "gelu";
        public int d_model { get; set; } = 384;
        public float dropout { get; set; }
        public float attention_dropout { get; set; } = 0.0f;
        public float activation_dropout { get; set; } = 0.0f;
        public float init_std { get; set; } = 0.02f;
        public bool scale_embedding { get; set; }
        public override int max_source_positions { get; set; } = 1500;
        public int max_target_positions { get; set; } = 448;
        public override int? pad_token_id { get; set; } = 50256;
        public override int? bos_token_id { get; set; } = 50256;
        public override int? eos_token_id { get; set; } = 50256;
        public List<int> suppress_tokens { get; set; }
        public List<int> begin_suppress_tokens { get; set; } = [220, 50256];
        public int classifier_proj_size { get; set; } = 256;
        public bool apply_spec_augment { get; set; }
        public override float mask_time_prob { get; set; } = 0.05f;
        public int mask_time_length { get; set; } = 10;
        public int mask_time_min_masks { get; set; } = 2;
        public float mask_feature_prob { get; set; }
        public int mask_feature_length { get; set; } = 10;
        public int mask_feature_min_masks { get; set; }
        public int median_filter_width { get; set; } = 7;
        public bool tie_word_embeddings { get; set; } = true;
        public List<List<long?>> forced_decoder_ids { get; set; }

        public WhisperConfig() { }

        public WhisperConfig(Dictionary<string, dynamic> kwargs = null) : base(kwargs)
        {
            this.PostInit(kwargs);
        }
    }
}
