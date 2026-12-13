using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.configuration_utils;
using TransformersSharp.Model;
using TransformersSharp.modeling_utils;
using TransformersSharp.output_capturing;
using static TorchSharp.torch;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.models.wav2vec2
{
    public class Wav2Vec2PreTrainedModel : PreTrainedModel
    {
        protected override bool _supports_flash_attn { get; set; } = true;
        protected override bool _supports_flex_attn { get; set; } = true;
        protected override bool _supports_sdpa { get; set; } = true;
        protected override Dictionary<string, dynamic> _can_record_outputs => new Dictionary<string, dynamic>()
        {
            {"hidden_states", new Type[] {typeof(Wav2Vec2EncoderLayer), typeof(Wav2Vec2EncoderLayerStableLayerNorm) } },
            {"attentions", new OutputRecorder() { target_class = typeof(Wav2Vec2Attention), index= 1, layer_name= "encoder" } }
        };

        public Wav2Vec2Config config { get; set; }
        public string base_model_prefix => "wav2vec2";
        public string main_input_name { get; set; } = "input_values";
        public string input_modalities { get; set; } = "audio";
        public bool supports_gradient_checkpointing { get; set; } = true;
        public string target_lang { get; set; }
        public Linear lm_head;

        public Wav2Vec2PreTrainedModel() { }

        public Wav2Vec2PreTrainedModel(PreTrainedConfig config, List<dynamic> args = null, Dictionary<string, dynamic> kwargs = null) : base(config, args, kwargs)
        {

        }

        /// <summary>
        /// Load a language adapter model from a pre-trained adapter model.
        /// </summary>
        /// <param name="target_lang"></param>
        /// <param name="force_load"></param>
        /// <param name="kwargs"></param>
        public async Task load_adapter(string target_lang, bool force_load = true, Dictionary<string, dynamic> kwargs = null)
        {
            if (this.config.adapter_attn_dim is null)
            {
                throw new ValueError($"Cannot load_adapter for {target_lang} if `config.adapter_attn_dim` is not defined.");
            }

            if (target_lang == this.target_lang && !force_load)
            {
                LogHelper.LogWarnning($"Adapter weights are already set to {target_lang}.");
                return;
            }

            kwargs ??= new Dictionary<string, dynamic>();

            string cache_dir = kwargs.pop("cache_dir", null);
            var force_download = kwargs.pop("force_download", false);
            Dictionary<string, string> proxies = kwargs.pop("proxies", null);
            var local_files_only = kwargs.pop("local_files_only", false);
            var token = kwargs.pop("token", null);
            string revision = kwargs.pop("revision", null);
            bool? use_safetensors = kwargs.pop("use_safetensors", null);
            var model_path_or_id = this.config.name_or_path;
            Dictionary<string, torch.Tensor> state_dict = null;
            string filepath = null;
            string weight_path = "";// null; ////to do

            // 1. Let's first try loading a safetensors adapter weight
            if (use_safetensors != false)
            {
                filepath = string.Format(modeling_wav2vec2.WAV2VEC2_ADAPTER_SAFE_FILE, target_lang);

                try
                {
                    weight_path = await utils.hub.cached_file(
                                       model_path_or_id,
                                       filename: filepath,
                                       force_download: force_download,
                                       proxies: proxies,
                                       local_files_only: local_files_only,
                                       token: token,
                                       revision: revision,
                                       cache_dir: cache_dir
                                   );

                    state_dict = null; // torch.load(weight_path); ////to do
                }
                catch (Exception ex)
                {
                    if (use_safetensors == true)
                    {
                        throw new OSError($"Can't load the model for '{model_path_or_id}'. If you were trying to load it" +
                            " from 'https://huggingface.co/models', make sure you don't have a local directory with the" +
                            $" same name. Otherwise, make sure '{model_path_or_id}' is the correct path to a" +
                            $" directory containing a file named {filepath}.");
                    }
                }
            }

            // 2. If this didn't work let's try loading a PyTorch adapter weight
            if (state_dict is null)
            {
                filepath = string.Format(modeling_wav2vec2.WAV2VEC2_ADAPTER_PT_FILE, target_lang);

                try
                {
                    weight_path = await utils.hub.cached_file(
                                        model_path_or_id,
                                        filename: filepath,
                                        force_download: force_download,
                                        proxies: proxies,
                                        local_files_only: local_files_only,
                                        token: token,
                                        revision: revision,
                                        cache_dir: cache_dir
                                    );

                    state_dict = null; // torch.load(weight_path /*, map_location: "cpu", weights_only: true*/ ); ////to do
                }
                catch (Exception ex)
                {
                    throw new OSError($"Can't load the model for '{model_path_or_id}'. If you were trying to load it" +
                        " from 'https://huggingface.co/models', make sure you don't have a local directory with the" +
                        $" same name. Otherwise, make sure '{model_path_or_id}' is the correct path to a" +
                        $" directory containing a file named {filepath}.");
                }
            }

            var adapter_weights = this._get_adapters();
            var unexpected_keys = state_dict.Keys.Except(adapter_weights.Keys).ToHashSet();
            var missing_keys = adapter_weights.Keys.Except(state_dict.Keys).ToHashSet();

            if (unexpected_keys.Count > 0)
            {
                throw new ValueError($"The adapter weights {weight_path} has unexpected keys: {unexpected_keys.ToFridenlyString()}.");
            }
            else if (missing_keys.Count > 0)
            {
                throw new ValueError($"The adapter weights {weight_path} has missing keys: {missing_keys.ToFridenlyString()}.");
            }

            // make sure now vocab size is correct
            var target_vocab_size = state_dict["lm_head.weight"].shape[0];

            if (target_vocab_size != this.config.vocab_size)
            {
                this.lm_head = nn.Linear(this.config.output_hidden_size.Value, target_vocab_size, device: this.device, dtype: this.dtype);

                this.config.vocab_size = target_vocab_size;
            }

            // make sure that adapter weights are put in exactly the same precision and device placement and overwritten adapter weights
            state_dict = state_dict.ToDictionary(item => item.Key, item => item.Value.to(adapter_weights[item.Key]));
            this.load_state_dict(state_dict, strict: false);

            // set target language correctly
            this.target_lang = target_lang;
        }

        private Dictionary<string, torch.Tensor> _get_adapters()
        {
            if (this.config.adapter_attn_dim is null)
            {
                throw new ValueError($"{this.GetType().Name} has no adapter layers. Make sure to define `config.adapter_attn_dim`.");
            }

            var adapter_weights = new Dictionary<string, torch.Tensor>();

            foreach (var (name, module) in this.named_modules())
            {
                if (module is Wav2Vec2AttnAdapterLayer layer)
                {
                    foreach (var (param_name, param) in layer.named_parameters())
                    {
                        adapter_weights[$"{name}.{param_name}"] = param;
                    }
                }
            }

            if (this is Wav2Vec2ForCTC ctc)
            {
                foreach (var (name, param) in ctc.lm_head.named_parameters())
                {
                    adapter_weights[$"lm_head.{name}"] = param;
                }
            }

            return adapter_weights;
        }

        protected torch.Tensor _get_feature_vector_attention_mask(long feature_vector_length, Tensor attention_mask, bool? add_adapter = null)
        {
            // Effectively attention_mask.sum(-1), but not inplace to be able to run
            // on inference mode.
            var non_padded_lengths = attention_mask.cumsum(dim: -1)[TensorIndex.Colon, -1];

            var output_lengths = this._get_feat_extract_output_lengths(non_padded_lengths, add_adapter: add_adapter);
            output_lengths = output_lengths.to(torch.int64);

            var batch_size = attention_mask.shape[0];

            attention_mask = torch.zeros([batch_size, feature_vector_length], dtype: attention_mask.dtype, device: attention_mask.device);

            // these two operations makes sure that all values before the output lengths idxs are attended to
            var arange = torch.arange(attention_mask.shape[0], device: attention_mask.device);
            attention_mask[arange, output_lengths - 1] = 1;
            attention_mask = attention_mask.flip([-1]).cumsum(-1).flip([-1]).@bool();

            return attention_mask;
        }

        /// <summary>
        /// Computes the output length of the convolutional layers
        /// </summary>
        /// <param name="input_lengths"></param>
        /// <param name="add_adapter"></param>
        /// <returns></returns>
        protected torch.Tensor _get_feat_extract_output_lengths(Tensor input_lengths, bool? add_adapter = null)
        {
            add_adapter = add_adapter is null ? this.config.add_adapter : add_adapter;

            Func<Tensor, int, int, Tensor> _conv_out_length = (input_length, kernel_size, stride) =>
            {
                // 1D convolutional layer output length formula taken
                // from https://pytorch.org/docs/stable/generated/torch.nn.Conv1d.html
                return torch.div(input_length - kernel_size, stride, rounding_mode: RoundingMode.floor) + 1;
            };

            foreach (var (kernel_size, stride) in this.config.conv_kernel.Zip(this.config.conv_stride, (k, v) => (k, v)))
            {
                input_lengths = _conv_out_length(input_lengths, kernel_size, stride);
            }

            if (add_adapter == true)
            {
                foreach (var _ in RangeHelper.GetRange(this.config.num_adapter_layers))
                {
                    input_lengths = _conv_out_length(input_lengths, 1, this.config.adapter_stride);
                }
            }

            return input_lengths;
        }

        protected override void _init_weights(nn.Module module)
        {
            base._init_weights(module);

            using (torch.no_grad())
            {
                // Wav2Vec2ForPreTraining last 2 linear layers need standard Linear init.
                if (module is Wav2Vec2ForPreTraining preTraining)
                {
                    preTraining.project_hid.reset_parameters();
                    preTraining.project_q.reset_parameters();
                }
                // gumbel softmax requires special init
                else if (module is Wav2Vec2GumbelVectorQuantizer vectorQuantizer)
                {
                    if (!vectorQuantizer.weight_proj.weight.is_hf_initialized)
                    {
                        torch.nn.init.normal_(vectorQuantizer.weight_proj.weight, mean: 0.0f, std: 1);
                    }

                    if (!vectorQuantizer.weight_proj.bias.is_hf_initialized)
                    {
                        torch.nn.init.zeros_(vectorQuantizer.weight_proj.bias);
                    }

                    if (!vectorQuantizer.codevectors.is_hf_initialized)
                    {
                        torch.nn.init.uniform_(vectorQuantizer.codevectors);
                    }
                }
                else if (module is Wav2Vec2PositionalConvEmbedding convEmbedding)
                {
                    if (!convEmbedding.conv.weight.is_hf_initialized)
                    {
                        torch.nn.init.normal_(convEmbedding.conv.weight, mean: 0, std: 2 * Math.Sqrt(1.0f / (convEmbedding.conv.kernel_size[0] * convEmbedding.conv.in_channels)));
                    }

                    if (!convEmbedding.conv.bias.is_hf_initialized)
                    {
                        torch.nn.init.constant_(convEmbedding.conv.bias, 0);
                    }
                }
                else if (module is Wav2Vec2FeatureProjection projection)
                {
                    var k = Math.Sqrt(1.0f / projection.projection.in_features);

                    if (!projection.projection.weight.is_hf_initialized)
                    {
                        torch.nn.init.uniform_(projection.projection.weight, low: -k, high: k);
                    }

                    if (!projection.projection.bias.is_hf_initialized)
                    {
                        torch.nn.init.uniform_(projection.projection.bias, low: -k, high: k);
                    }
                }
                else if (module is Conv1d conv1D)
                {
                    if (!conv1D.weight.is_hf_initialized)
                    {
                        torch.nn.init.kaiming_normal_(conv1D.weight);
                    }

                    if (conv1D.bias is not null && !conv1D.bias.is_hf_initialized)
                    {
                        var k = Math.Sqrt(conv1D.groups * 1.0 / (conv1D.in_channels * conv1D.kernel_size[0]));

                        torch.nn.init.uniform_(conv1D.bias, low: -k, high: k);
                    }
                }
            }
        }
    }
}
