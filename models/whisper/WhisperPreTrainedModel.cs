using System;
using System.Collections.Generic;
using System.Text;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.configuration_utils;
using TransformersSharp.modeling_utils;
using TransformersSharp.tokenization;
using nn = TorchSharp.torch.nn;

namespace TransformersSharp.models.whisper
{
    public class WhisperPreTrainedModel: PreTrainedModel
    {
        private bool _can_compile_fullgraph { get; set; } = true;
        internal override HashSet<string> _no_split_modules { get; set; } = ["WhisperEncoderLayer", "WhisperDecoderLayer"];
        protected override bool _supports_flash_attn { get; set; } = true;
        protected override bool _supports_sdpa { get; set; } = true;
        protected override bool _supports_flex_attn { get; set; } = true;
        
        public override string base_model_prefix { get; set; } = "model";
        public override string main_input_name { get; set; } = "input_features";
        public override dynamic input_modalities { get; set; } = new List<string>() { "audio", "text" };
        public override bool supports_gradient_checkpointing { get; set; } = true;

        public WhisperPreTrainedModel(): base() { }

        public WhisperPreTrainedModel(PreTrainedConfig config, List<dynamic> args = null, Dictionary<string, dynamic> kwargs = null) : base(config, args, kwargs)
        {

        }

        protected override void _init_weights(nn.Module module)
        {
            base._init_weights(module);

            using(torch.no_grad())
            {
                if(module is WhisperEncoder encoder)
                {
                    var shape = encoder.embed_positions.weight.shape;

                    initialization.copy_(encoder.embed_positions.weight, modeling_whisper.sinusoids(shape[0], shape[1]));
                }
                else if(module is WhisperForAudioClassification audio)
                {
                    if(this.config.use_weighted_layer_sum)
                    {
                        initialization.constant_(audio.layer_weights, 1.0f / (this.config.num_hidden_layers + 1));
                    }
                }
            }
        }

        /// <summary>
        /// Computes the output length of the convolutional layers
        /// </summary>
        /// <param name="input_lengths"></param>
        /// <returns></returns>
        private torch.Tensor _get_feat_extract_output_lengths(torch.Tensor input_lengths)
        {
            input_lengths = torch.floor((input_lengths - 1) / 2.0f) + 1;

            return input_lengths;
        }
    }
}
