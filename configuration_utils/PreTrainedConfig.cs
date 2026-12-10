using NaturalSort.Extension;
using Newtonsoft.Json;
using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;
using System.Reflection;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.Extension;
using TransformersSharp.generation.configuration_utils;
using TransformersSharp.modeling_rope_utils;
using TransformersSharp.quantization_config;
using TransformersSharp.utils;
using static Tensorboard.CostGraphDef.Types;

namespace TransformersSharp.configuration_utils
{
    public class PreTrainedConfig : PushToHubMixin // HeterogeneousConfigMixin ////to do
    {
        internal string _auto_class { get; set; }
        internal string _name_or_path { get; set; }
        internal string _commit_hash { get; set; }
        private bool? _output_attentions { get; set; }
        internal dynamic _attn_implementation_internal { get; set; }
        internal string _experts_implementation { get; set; }
        private static string _FLOAT_TAG_KEY = "__float__";
        private static readonly Dictionary<string, float> _FLOAT_TAG_VALUES = new Dictionary<string, float>() { { "Infinity", float.PositiveInfinity }, { "-Infinity", float.NegativeInfinity }, { "NaN", float.NaN } };
        private RotaryEmbeddingConfigMixin _rotaryEmbeddingConfigMixin = null;

        public string LocalModelDatFilePath { get; set; }
        public bool ShowStateDictReport { get; set; }
        public string name_or_path { get { return this._name_or_path; } set { this._name_or_path = value; } }
        public static string base_config_key { get; set; } = "";
        public Dictionary<string, PreTrainedConfig> sub_configs { get; set; } = new Dictionary<string, PreTrainedConfig>();
        public bool has_no_defaults_at_init { get; set; } = false;
        public virtual List<string> keys_to_ignore_at_inference { get; set; } = new List<string>();
        public virtual Dictionary<string, string> attribute_map { get; set; } = new Dictionary<string, string>();
        public Dictionary<string, dynamic> base_model_tp_plan { get; set; }
        public Dictionary<string, dynamic> base_model_fsdp_plan { get; set; } = new Dictionary<string, dynamic>()
        {
            { "embed_tokens", "free_full_weight" },
            { "layers.*", "free_full_weight" },
            { "norm", "keep_full_weight" }
        };

        public List<List<string>> base_model_pp_plan { get; set; }
        public List<List<string>> base_model_ep_plan { get; set; }
        public QuantizationConfigMixin quantization_config { get; set; }

        public bool use_weighted_layer_sum { get; set; }
        public virtual int num_hidden_layers { get; set; }
        public virtual int hidden_size { get; set; }
        // Attributes set internally when saving and used to infer model
        // class for `Auto` mapping
        public virtual string model_type { get; }
        public string transformers_version { get; set; }
        public List<string> architectures { get; set; }
        public virtual long? vocab_size { get; set; }
        public virtual int? pad_token_id { get; set; }
        public virtual int? bos_token_id { get; set; }
        public virtual int? eos_token_id { get; set; }
        public virtual float mask_time_prob { get; set; }
        public virtual int max_source_positions { get; set; }

        // Common attributes for all models
        public bool? output_hidden_states { get; set; } = false;
        public bool? return_dict { get; set; } = true;
        public dynamic dtype { get; set; }
        public int chunk_size_feed_forward { get; set; } = 0;
        public virtual bool is_encoder_decoder { get; set; }
        public int? num_labels { get; set; }

        // Fine-tuning task arguments
        public Dictionary<int, string> id2label { get; set; }
        public Dictionary<string, string> label2id { get; set; }
        public string problem_type { get; set; }
        public Dictionary<string, PreTrainedConfig> per_layer_config { get; set; }

        public dynamic experts_implementation_internal { get; set; }
        public dynamic experts_implementation { get; set; }
        public RotaryEmbeddingConfigMixin RotaryEmbeddingConfigMixin => this._rotaryEmbeddingConfigMixin;
        public Dictionary<string, Dictionary<string, dynamic>> custom_pipelines { get; set; }
        public Dictionary<string, dynamic> auto_map { get; set; }
        public Dictionary<string, dynamic> kwargs { get; set; }

        public dynamic attn_implementation
        {
            get
            {
                return this._attn_implementation_internal;
            }
            set
            {
                //Set if for current config
                var current_attn = this._attn_implementation_internal;

                this._attn_implementation_internal = !ObjectHelper.IsDictionary(value) ? value : value.get("", current_attn);

                // Set it recursively on the subconfigs
                foreach (var (subconfig_key, subconfig) in this.sub_configs)
                {
                    if (subconfig is not null)
                    {
                        var current_subconfig_attn = subconfig.attn_implementation;

                        subconfig.attn_implementation = !ObjectHelper.IsDictionary(value) ? value : value.get(subconfig_key, current_subconfig_attn);
                    }
                }
            }
        }

        public PreTrainedConfig(Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            this.kwargs = kwargs;

            this._rotaryEmbeddingConfigMixin = new RotaryEmbeddingConfigMixin();

            Type cls = kwargs.pop("cls", typeof(PreTrainedConfig));

            // Extract only the fields that are part of the dataclass
            var dataclass_fields = cls.GetProperties(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
            var fieldNames = dataclass_fields.Select(item => item.Name).ToArray();
            var standard_kwargs = kwargs.Where(item => fieldNames.Contains(item.Key)).ToDictionary();

            // Pass any additional kwargs to `__post_init__` and let the object
            foreach (var f in dataclass_fields)
            {
                if (standard_kwargs.ContainsKey(f.Name))
                {
                    object obj = ObjectHelper.GetObjectByType(standard_kwargs[f.Name], f.PropertyType);

                    this.setattr(f.Name, obj);
                }
            }

            // decide whether to set the attr or use for different purposes (e.g. BC checks)
            var additional_kwargs = new Dictionary<string, dynamic>();

            foreach (var kv in kwargs)
            {
                if (!fieldNames.Contains(kv.Key))
                {
                    additional_kwargs[kv.Key] = kv.Value;
                }
            }
        }

        public virtual void PostInit(Dictionary<string, dynamic> kwargs)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            // BC for the `torch_dtype` argument instead of the simpler `dtype`
            // Do not warn, as it would otherwise always be triggered since most configs on the hub have `torch_dtype`
            string torch_dtype = kwargs.pop("torch_dtype", null);

            if (torch_dtype is not null)
            {
                // If both are provided, keep `dtype`
                this.dtype = this.dtype is not null ? this.dtype : torch_dtype;
            }

            if (this.dtype is not null && this.dtype is string && import_utils.is_torch_available())
            {
                this.dtype = torch.get_default_dtype();
            }

            // Keep the default value of `num_labels=2` in case users have saved a classifier with 2 labels
            // Our configs prev wouldn't save `id2label` for 2 labels because it is the default. In all other
            // cases we expect the config dict to have an `id2label` field if it's a clf model, or not otherwise
            if (this.id2label is null)
            {
                this.num_labels = kwargs.GetValueOrDefault("num_labels", this.num_labels ?? 2);
            }
            else
            {
                if (kwargs.GetValueOrDefault("num_labels") is not null && this.id2label.Count != kwargs.GetValueOrDefault("num_labels"))
                {
                    LogHelper.LogWarnning($"You passed `num_labels={kwargs.GetValueOrDefault("num_labels")}` which is incompatible to " +
                        $"the `id2label` map of length `{this.id2label.Count}`.");
                }
            }

            if (this.problem_type == "single_label_classification" && this.num_labels == 1)
            {
                throw new Exception("`problem_type=\"single_label_classification\"` requires `num_labels > 1`. For binary " +
                    "classification use `num_labels=2`, or use `problem_type=\"regression\"` for a " +
                    "single-output regression head.");
            }

            // BC for rotary embeddings. We will pop out legacy keys from kwargs and rename to new format
            if (this.hasattr("rope_parameters"))
            {
                kwargs = this._rotaryEmbeddingConfigMixin.convert_rope_params_to_dict(kwargs);
            }
            else if (kwargs.GetValueOrDefault("rope_scaling") != null && kwargs.GetValueOrDefault("rope_theta") != null)
            {
                LogHelper.LogWarnning($"{this.GetType().Name} got `key=rope_scaling` in kwargs but hasn't set it as attribute. " +
                    "For RoPE standardization you need to set `this.rope_parameters` in model's config. ");

                kwargs = this._rotaryEmbeddingConfigMixin.convert_rope_params_to_dict(kwargs);
            }

            // Parameters for sequence generation saved in the config are popped instead of loading them.
            foreach (var parameter_name in GenerationConfig.get_default_generation_params().Keys)
            {
                kwargs.pop(parameter_name, null);
            }

            // Name or path to the pretrained checkpoint
            this._name_or_path = kwargs.pop("_name_or_path", "");
            this._commit_hash = kwargs.pop("_commit_hash", null);

            // Attention/Experts implementation to use, if relevant (it sets it recursively on sub-configs)
            this._output_attentions = kwargs.pop("output_attentions", false);
            this.attn_implementation = kwargs.pop("attn_implementation", null);
            this._experts_implementation = kwargs.pop("experts_implementation", null);

            // HeterogeneousConfigMixin: `per_layer_config` should be applied last, as heterogeneity needs to have all of the other kwargs set
            var per_layer_config = kwargs.pop("per_layer_config", null);
            var properties = ObjectHelper.GetProperties(this);

            // Additional attributes without default values
            foreach (var kv in kwargs)
            {
                string key = kv.Key;
                object value = kv.Value;

                try
                {
                    // Check this to avoid deserializing problematic fields from hub configs - they should use the public field
                    if (key != "_attn_implementation_internal" && key != "_experts_implementation_internal")
                    {
                        var property = properties.FirstOrDefault(item => item.Name == key);

                        if (property != null)
                        {
                            this.setattr(key, value != null ? ObjectHelper.GetObjectByType(value, property.PropertyType) : null);
                        }
                    }
                }
                catch (Exception ex)
                {
                    LogHelper.LogError($"Can't set {key} with value {value} for {this.GetName()}");
                    throw ex;
                }
            }

            // HeterogeneousConfigMixin
            if (per_layer_config is not null)
            {
                this.per_layer_config = per_layer_config;
            }

            // TODO: to support models whose input embedding module is not named `embed_tokens` (e.g. GPT-NeoX's `embed_in`).
            if (this.getattr("tie_word_embeddings", false) && this.base_model_tp_plan is not null)
            {
                this.base_model_tp_plan ??= new Dictionary<string, dynamic>();

                this.base_model_tp_plan.Add("embed_tokens", "embedding_rowwise");
            }
        }

        public static async Task<(Dictionary<string, dynamic>, Dictionary<string, dynamic>)> get_config_dict(string pretrained_model_name_or_path, Dictionary<string, dynamic> kwargs)
        {
            var original_kwargs = kwargs.clone();

            // Get config dict associated with the base config file
            var (config_dict, args) = await _get_config_dict(pretrained_model_name_or_path, kwargs);

            if (config_dict is null)
            {
                return (new Dictionary<string, dynamic>(), args);
            }

            if (config_dict.ContainsKey("_commit_hash"))
            {
                original_kwargs["_commit_hash"] = config_dict["_commit_hash"];
            }

            // That config file may point us toward another config file to use.
            if (config_dict.ContainsKey("configuration_files"))
            {
                var configuration_file = get_configuration_file(config_dict["configuration_files"]);

                original_kwargs.Add("_configuration_file", configuration_file);

                var result = await _get_config_dict(pretrained_model_name_or_path, original_kwargs);

                config_dict = result.Item1;
                args = result.Item2;
            }

            return (config_dict, args);
        }

        /// <summary>
        /// Get the configuration file to use for this version of transformers.
        /// </summary>
        /// <param name="configuration_files"></param>
        /// <returns></returns>
        public static string get_configuration_file(List<string> configuration_files)
        {
            var configuration_files_map = new Dictionary<string, dynamic>();

            foreach (string file_name in configuration_files)
            {
                if (file_name.StartsWith("config.") && file_name.EndsWith(".json") && file_name != "config.json")
                {
                    var v = file_name.RemovePrefix("config.").RemoveSuffix(".json");
                    configuration_files_map[v] = file_name;
                }
            }

            var available_versions = configuration_files_map.Keys.OrderBy(item => item, StringComparison.OrdinalIgnoreCase.WithNaturalSort()).ToList();

            // Defaults to FULL_CONFIGURATION_FILE and then try to look at some newer versions.
            var configuration_file = UtilsInitor.CONFIG_NAME;

            var transformers_version = Initor.VERSION;

            foreach (var v in available_versions)
            {
                if (string.Compare(v, transformers_version) <= 0) ////to do
                {
                    configuration_file = configuration_files_map[v];
                }
                else
                {
                    // No point going further since the versions are sorted.
                    break;
                }
            }

            return configuration_file;
        }

        private static async Task<(Dictionary<string, dynamic>, Dictionary<string, dynamic>)> _get_config_dict(string pretrained_model_name_or_path, Dictionary<string, dynamic> kwargs)
        {
            var cache_dir = kwargs.pop("cache_dir", null);
            var force_download = kwargs.pop("force_download", false);
            var proxies = kwargs.pop("proxies", null);
            var token = kwargs.pop("token", null);
            var local_files_only = kwargs.pop("local_files_only", false);
            var revision = kwargs.pop("revision", null);
            var trust_remote_code = kwargs.pop("trust_remote_code", null);
            var subfolder = kwargs.pop("subfolder", "");
            var from_pipeline = kwargs.pop("_from_pipeline", null);
            var from_auto_class = kwargs.pop("_from_auto", false);
            var commit_hash = kwargs.pop("_commit_hash", null);
            var gguf_file = kwargs.GetValueOrDefault("gguf_file");

            if (trust_remote_code == true)
            {
                LogHelper.LogWarnning("The argument `trust_remote_code` is to be used with Auto classes. It has no effect here and is ignored.");
            }

            var user_agent = new Dictionary<string, dynamic>() { { "file_type", "config" }, { "from_auto_class", from_auto_class } };

            if (from_pipeline is not null)
            {
                user_agent["using_pipeline"] = from_pipeline;
            }

            var is_local = Directory.Exists(pretrained_model_name_or_path);

            string resolved_config_file = null;
            string configuration_file = null;

            if (File.Exists(Path.Combine(subfolder, pretrained_model_name_or_path)))
            {
                // Special case when pretrained_model_name_or_path is a local file
                resolved_config_file = pretrained_model_name_or_path;
                is_local = true;
            }
            else
            {
                configuration_file = gguf_file is null ? kwargs.pop("_configuration_file", UtilsInitor.CONFIG_NAME) : gguf_file;

                try
                {
                    var args = new Dictionary<string, object>()
                    {
                        {"cache_dir" , cache_dir },
                        {"force_download" , force_download},
                        {"proxies" , proxies},
                        {"local_files_only" , local_files_only},
                        {"token" , token},
                        {"user_agent" , user_agent},
                        {"revision" , revision},
                        {"subfolder" , subfolder},
                        {"_commit_hash"  , commit_hash}
                    };

                    // Load from local folder or from cache or download from model Hub and cache
                    resolved_config_file = await hub.cached_file(pretrained_model_name_or_path, configuration_file, kwargs: args.clone());

                    if (resolved_config_file is null)
                    {
                        return (null, kwargs.clone());
                    }

                    commit_hash = hub.extract_commit_hash(resolved_config_file, commit_hash);
                }
                catch (Exception ex)
                {
                    throw new IOException($"Can't load the configuration of '{pretrained_model_name_or_path}'. If you were trying to load it" +
                        " from 'https://huggingface.co/models', make sure you don't have a local directory with the same" +
                        $" name. Otherwise, make sure '{pretrained_model_name_or_path}' is the correct path to a directory" +
                        $" containing a {configuration_file} file");
                }
            }

            Dictionary<string, dynamic> config_dict = null;

            try
            {
                if (gguf_file != null)
                {
                    // A GGUF repo ships no `config.json`: the metadata is the config. Architectures the fast
                    // reader covers rebuild it from those keys; the rest go to the legacy reader.

                    ////to do
                }
                else
                {
                    // Load config dict
                    config_dict = _dict_from_json_file(resolved_config_file);
                }

                config_dict["_commit_hash"] = commit_hash;
            }
            catch (Exception)
            {
                throw new IOException($"It looks like the config file at '{resolved_config_file}' is not a valid JSON file.");
            }

            if (is_local)
                LogHelper.LogInfo($"loading configuration file {resolved_config_file}");
            else
                LogHelper.LogInfo($"loading configuration file {configuration_file} from cache at {resolved_config_file}");

            // timm models are not saved with the model_type in the config file
            if (!config_dict.ContainsKey("model_type") && is_timm_config_dict(config_dict))
            {
                config_dict["model_type"] = "timm_wrapper";
            }

            // Some checkpoints may contain the wrong model_type in the config file.
            // Allow the user to override it but warn them that it might not work.
            if (kwargs.ContainsKey("model_type") && config_dict["model_type"] != kwargs["model_type"])
            {
                LogHelper.LogWarnning($"{configuration_file} has 'model_type={config_dict["model_type"]}' but you overrode " +
                                      $"it with 'model_type={kwargs["model_type"]}'. This may lead to unexpected behavior.");

                config_dict["model_type"] = kwargs["model_type"];
            }

            return (config_dict, kwargs);
        }

        /// <summary>
        /// Checks whether a config dict is a timm config dict.
        /// </summary>
        /// <param name="config_dict"></param>
        /// <returns></returns>
        public static bool is_timm_config_dict(Dictionary<string, dynamic> config_dict)
        {
            return config_dict.ContainsKey("pretrained_cfg");
        }

        private static dynamic _dict_from_json_file(string json_file)
        {
            var config_dict = FileHelper.ReadFileAsJson(json_file);

            return _decode_special_floats(config_dict);
        }

        /// <summary>
        /// Iterates over the passed object and decode specific floats that cannot be JSON-serialized. Python's JSON
        /// engine saves floats like `Infinity` (+/-) or `NaN` which are not compatible with other JSON engines.
        /// </summary>
        /// <param name="obj"></param>
        /// <returns></returns>
        private static dynamic _decode_special_floats(dynamic obj)
        {
            if (obj is Dictionary<string, dynamic> dict)
            {
                if (dict.Keys.All(item => item == _FLOAT_TAG_KEY) && obj[_FLOAT_TAG_KEY] is string)
                {
                    var tag = obj[_FLOAT_TAG_KEY];

                    if (_FLOAT_TAG_VALUES.ContainsKey(tag))
                    {
                        return _FLOAT_TAG_VALUES[tag];
                    }

                    return obj;
                }

                Dictionary<string, dynamic> result = new Dictionary<string, dynamic>();

                foreach (var kv in dict)
                {
                    result.Add(kv.Key, _decode_special_floats(kv.Value));
                }

                return result;
            }

            if (ObjectHelper.IsList(obj))
            {
                return (obj as List<dynamic>).Select(item => _decode_special_floats(item)).ToList();
            }

            return obj;
        }

        /// <summary>
        /// Instantiate a [`PreTrainedConfig`] (or a derived class) from a pretrained model configuration.
        /// </summary>
        /// <param name="pretrained_model_name_or_path"></param>
        /// <param name="cache_dir"></param>
        /// <param name="force_download"></param>
        /// <param name="local_files_only"></param>
        /// <param name="token"></param>
        /// <param name="revision"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public async Task<(PreTrainedConfig, Dictionary<string, dynamic>)> from_pretrained(string pretrained_model_name_or_path, string cache_dir = null, bool force_download = false, bool local_files_only = false,
            dynamic token = null, string revision = "main", Dictionary<string, dynamic> kwargs = null)
        {
            kwargs["cache_dir"] = cache_dir;
            kwargs["force_download"] = force_download;
            kwargs["local_files_only"] = local_files_only;
            kwargs["revision"] = revision;

            Type cls = kwargs.get("cls", typeof(PreTrainedConfig));

            if (cls != typeof(PreTrainedConfig) && !cls.IsSubclassOf(typeof(PreTrainedConfig)))
            {
                throw new NotSupportedException($"Not support for type:{cls.Name}.");
            }

            var (config_dict, args) = await PreTrainedConfig.get_config_dict(pretrained_model_name_or_path, kwargs.clone());

            if (!string.IsNullOrEmpty(PreTrainedConfig.base_config_key) && config_dict.ContainsKey(PreTrainedConfig.base_config_key))
            {
                config_dict = config_dict[PreTrainedConfig.base_config_key];
            }

            var cfg = Activator.CreateInstance(cls, kwargs);

            if (config_dict.ContainsKey("model_type") && cfg.hasattr("model_type") && config_dict["model_type"] != cfg.getattr<string>("model_type"))
            {
                // sometimes the config has no `base_config_key` if the config is used in several composite models
                // e.g. LlamaConfig. In that case we try to see if there is match in `model_type` before raising a warning
                foreach (var v in config_dict.Values)
                {
                    if (v is Dictionary<string, dynamic> dict)
                    {
                        if (dict.GetValueOrDefault("model_type") == model_type)
                        {
                            config_dict = v;
                        }
                    }
                }

                // raise warning only if we still can't see a match in `model_type`
                if (config_dict["model_type"] != model_type)
                {
                    LogHelper.LogWarnning($"You are using a model of type `{config_dict["model_type"]}` to instantiate a model of type " +
                        $"`{model_type}`. This may be expected if you are loading a checkpoint that shares a subset " +
                        $"of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise " +
                        $"not supported and can yield errors. Please verify that the checkpoint is compatible with the " +
                        "model you are instantiating.");
                }
            }

            return PreTrainedConfig.from_dict(config_dict, args.clone());
        }

        /// <summary>
        /// Instantiates a [`PreTrainedConfig`] from a Python dictionary of parameters.
        /// </summary>
        /// <param name="config_dict"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public static (PreTrainedConfig, Dictionary<string, dynamic>) from_dict(Dictionary<string, dynamic> config_dict, Dictionary<string, dynamic> kwargs)
        {
            var return_unused_kwargs = kwargs.pop("return_unused_kwargs", false);

            // The commit hash might have been updated in the `config_dict`, we don't want the kwargs to erase that update.
            if (kwargs.ContainsKey("_commit_hash") && config_dict.ContainsKey("_commit_hash"))
            {
                kwargs["_commit_hash"] = config_dict["_commit_hash"];
            }

            // To remove arg here are those passed along for our internal telemetry but we still need to remove them
            List<string> to_remove = ["_from_auto", "_from_pipeline"];
            string[] valid_fields = [
                "num_labels",
                "attn_implementation",
                "experts_implementation",
                "output_attentions",
                "torch_dtype",
                "dtype",
                "name_or_path",
            ];

            Type cls = kwargs.pop("cls", typeof(PreTrainedConfig));

            foreach (var item in kwargs)
            {
                var key = item.Key;
                var value = item.Value;

                if (key != "torch_dtype" && key != "dtype")
                {
                    config_dict[key] = value;
                    to_remove.Add(key);
                }
                else if (value?.ToString() != "auto")
                {
                    config_dict[key] = value;
                }
            }

            config_dict["cls"] = cls;

            PreTrainedConfig config = (PreTrainedConfig)Activator.CreateInstance(cls, config_dict);

            foreach (var item in kwargs)
            {
                string key = item.Key;
                object value = item.Value;

                if (config.hasattr(key))
                {
                    var current_attr = config.getattr<object>(key);

                    // To authorize passing a custom subconfig as kwarg in models that have nested configs.
                    // We need to update only custom kwarg values instead and keep other attr in subconfig.
                    if (current_attr is PreTrainedConfig && value is Dictionary<string, dynamic> dict)
                    {
                        Dictionary<string, dynamic> current_attr_updated = null;// current_attr.to_dict(); ////to do
                        current_attr_updated.update(dict);
                        value = null; // current_attr.__class__(current_attr_updated); ////to do
                    }

                    config.setattr(key, value);
                    to_remove.Add(key);
                }
            }

            foreach (var key in to_remove)
            {
                kwargs.pop(key, null);
            }

            LogHelper.LogInfo($"Model config {config}");

            return (config, return_unused_kwargs ? kwargs : null);
        }

        /// <summary>
        /// Returns the text config related to the text input (encoder) or text output (decoder) of the model. The
        /// `decoder` and `encoder` input arguments can be used to specify which end of the model we are interested in,
        /// which is useful on models that have both text input and output modalities.
        /// </summary>
        /// <param name="decoder"></param>
        /// <param name="encoder"></param>
        /// <returns></returns>
        public PreTrainedConfig get_text_config(bool? decoder = null, bool? encoder = null)
        {
            var return_both = decoder == encoder;  // both unset or both set -> search all possible names
            string[] decoder_possible_text_config_names = ["decoder", "generator", "text_config"];
            string[] encoder_possible_text_config_names = ["text_encoder"];
            string[] possible_text_config_names = null;

            if (return_both)
            {
                possible_text_config_names = Enumerable.Concat(encoder_possible_text_config_names, decoder_possible_text_config_names).ToArray();
            }
            else if (decoder == true)
            {
                possible_text_config_names = decoder_possible_text_config_names;
            }
            else
            {
                possible_text_config_names = encoder_possible_text_config_names;
            }

            var valid_text_config_names = new List<string>();

            dynamic text_config = null;

            foreach (var text_config_name in possible_text_config_names)
            {
                if (this.hasattr(text_config_name))
                {
                    text_config = this.getattr<dynamic>(text_config_name, null);

                    if (text_config is not null)
                    {
                        valid_text_config_names.Add(text_config_name);
                    }
                }
            }

            dynamic config_to_return = null;

            if (valid_text_config_names.Count > 1)
            {
                throw new ValueError($"Multiple valid text configs were found in the model config: {valid_text_config_names}. In this " +
                    "case, using `get_text_config()` would be ambiguous. Please specify the desired text config directly, " +
                    "e.g. `text_config = config.sub_config_name`");
            }
            else if (valid_text_config_names.Count == 1)
            {
                config_to_return = this.getattr<dynamic>(valid_text_config_names[0]);
            }
            else
            {
                config_to_return = this;
            }

            // handle legacy models with flat config structure, when we only want one of the configs
            if (!return_both && valid_text_config_names.Count == 0 && config_to_return.is_encoder_decoder)
            {
                config_to_return = ObjectHelper.Clone(config_to_return);
                var prefix_to_keep = decoder == true ? "decoder" : "encoder";
                Dictionary<string,dynamic> dict = config_to_return.to_dict();

                foreach (var item in dict)
                {
                    string key = item.Key;
                    dynamic value = item.Value;

                    // NOTE: We can't discard keys because:
                    // 1) we can't truly delete a cls attribute on a dataclass; 2) we can't set the value to `None` due to
                    // strict validation. So we just keep it as is, since there are only a couple old models falling in this condition
                    if (key.StartsWith(prefix_to_keep))
                    {
                        string new_key = null;

                        // [encoder/decoder]_layers -> num_hidden_layers
                        if (key == prefix_to_keep + "_layers")
                        {
                            new_key = "num_hidden_layers";
                        }
                        // [encoder/decoder]_attention_heads -> num_attention_heads
                        else if (key == prefix_to_keep + "_attention_heads")
                        {
                            new_key = "num_attention_heads";
                        }
                        // e.g. encoder_hidden_act -> hidden_act
                        else
                        {
                            new_key = key.Substring(prefix_to_keep.Length + 1);
                        }

                        // Does the class map the new key into a different attribute name at read time? if so, let's write
                        // into that attribute instead
                        if ((config_to_return as object).hasattr(new_key))
                        {
                            new_key = config_to_return.attribute_map[new_key];
                        }

                        value = (config_to_return as object).getattr<dynamic>(key);

                        (config_to_return as object).setattr(new_key, value as object);
                    }
                }
            }

            return config_to_return;
        }

        public Dictionary<string, dynamic> to_dict()
        {
            return JsonConvert.DeserializeObject<Dictionary<string, dynamic>>(JsonConvert.SerializeObject(this));
        }

        /// <summary>
        /// Checks if there are generation parameters in `PreTrainedConfig` instance. Note that
        /// we should not save generation params in PreTrainedConfig, and we will raise error
        /// if there are any.
        /// </summary>
        /// <returns></returns>
        internal Dictionary<string, dynamic> _get_generation_parameters()
        {
            var generation_params = new Dictionary<string, dynamic>();

            var default_config = !this.has_no_defaults_at_init ? this.to_dict() : new Dictionary<string, dynamic>();

            foreach(var key in GenerationConfig._get_default_generation_params().Keys)
            {
                if(key == "use_cache")
                {
                    continue;  // common key for most models
                }

                if(this.hasattr(key) && this.getattr<dynamic>(key) is not null && default_config.ContainsKey(key))
                {
                    generation_params[key] = this.getattr<dynamic>(key);
                }
            }

            return generation_params;
        }       
    }
}
