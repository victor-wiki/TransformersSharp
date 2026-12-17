using HuggingFaceHubSharp;
using NaturalSort.Extension;
using Newtonsoft.Json;
using NumSharp;
using SharpUtility.Extension;
using SharpUtility.Helper;
using System.Reflection;
using System.Text.RegularExpressions;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.configuration_utils;
using TransformersSharp.conversion;
using TransformersSharp.core_model_loading;
using TransformersSharp.distributed;
using TransformersSharp.Extension;
using TransformersSharp.generation.configuration_utils;
using TransformersSharp.generation.utils;
using TransformersSharp.integrations;
using TransformersSharp.Model;
using TransformersSharp.modeling_outputs;
using TransformersSharp.quantizers;
using TransformersSharp.torch_utils;
using TransformersSharp.typing;
using TransformersSharp.utils;
using static TorchSharp.torch;
using AttributeError = PyException.common.AttributeError;
using nn = TorchSharp.torch.nn;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.modeling_utils
{
    /// <summary>
    /// Base class for all models.
    /// 
    /// [`PreTrainedModel`] takes care of storing the configuration of the models and handles methods for loading,
    /// downloading and saving models as well as a few methods common to all models to:
    /// - resize the input embeddings
    /// </summary>
    public class PreTrainedModel : nn.Module<ModelForwardInfo, ModelOutput> //,EmbeddingAccessMixin,  PushToHubMixin, PeftAdapterMixin, DistributedMixin
    {
        #region Fields & Properites
        private Dictionary<string, dynamic> kwargs = null;
        private bool _use_kernels = false;
        private dynamic _auto_class = null;
        private bool _is_stateful = false;
        private dynamic _can_set_experts_implementation_cached_value = null;
        private HashSet<string> _skip_keys_device_placement = null;
        private HashSet<string> _keep_in_fp32_modules = null;
        private HashSet<string> _keep_in_fp32_modules_strict = null;
        protected virtual Dictionary<string, string> _tied_weights_keys { get; set; }
        private HashSet<string> _keys_to_ignore_on_load_missing = null;
        private HashSet<string> _keys_to_ignore_on_load_unexpected = null;
        private HashSet<string> _keys_to_ignore_on_save = null;
        private bool _supports_flash_attn_2 = false;
        private List<string> _compatible_flash_implementations = null;
        private bool _supports_context_parallel = true;
        private bool _can_compile_fullgraph = false;
        private bool _supports_attention_backend = false;
        private CompileConfig _last_compile_config = null;

        protected virtual bool _supports_sdpa { get; set; }
        protected virtual bool _supports_flash_attn { get; set; }
        protected virtual bool _supports_flex_attn { get; set; }
        protected virtual Dictionary<string, dynamic> _can_record_outputs { get; }
        internal virtual HashSet<string> _no_split_modules { get; set; }
        internal bool _output_capturing_hooks_installed;

        public virtual PreTrainedConfig config { get; set; }
        public dynamic kernel_config { get; set; }
        public string name_or_path { get; set; }
        public virtual Type config_class { get; set; }
        public GenerationConfig generation_config_class { get; set; }
        public virtual string base_model_prefix { get; set; }
        public List<string> model_tags { get; set; }
        public virtual string main_input_name { get; set; } = "input_ids";
        public virtual dynamic input_modalities { get; set; } = "text";
        public virtual bool supports_gradient_checkpointing { get; set; }
        public Dictionary<string, string> all_tied_weights_keys { get; set; }
        public List<WeightTransform> weight_conversions { get; set; }
        public dynamic pp_stage { get; set; }
        public HfQuantizer hf_quantizer { get; set; }
        public string quantization_method { get; set; }
        public bool is_quantized { get; set; }
        public bool use_kernels
        {
            get => this._use_kernels;
            set
            {
                // Avoid re-kernelizing if already enabled
                this._use_kernels = value;

                if (!value)
                {
                    LogHelper.LogWarnning("Disabling kernels at runtime is a no-op as there is no 'unkernelize' routine; keeping current kernels active.");
                }
            }
        }        

        public torch.Device device => this.parameters().FirstOrDefault()?.device;
        public torch.ScalarType? dtype => this.parameters().FirstOrDefault(item => item.is_floating_point())?.dtype;

        public Func<nn.Module, Action<nn.Module, bool>, bool, nn.Module> smart_apply = null;
        public Dictionary<string, dynamic> hf_device_map { get; set; }
        public virtual GenerationMixin generationMixin { get; set; }

        /// <summary>
        /// `torch.nn.Module`: The main body of the model.
        /// </summary>
        public dynamic base_model
        {
            get
            {
                return this.getattr<dynamic>(this.base_model_prefix, this);
            }
        }
        #endregion

        public PreTrainedModel() : base(nameof(PreTrainedModel))
        {
            
        }

        public PreTrainedModel(PreTrainedConfig config, List<dynamic> args = null, Dictionary<string, dynamic> kwargs = null) : base(nameof(PreTrainedModel))
        {
            this.kwargs = kwargs;
            this.init(config);
        }

        private void init(PreTrainedConfig config)
        {
            this.config = config;
            this.name_or_path = config.name_or_path;

            // Make kernel_config an attribute that can be used by the model.
            this.kernel_config = null;

            // Check the attention implementation is supported, or set it if not yet set (on the internal attr, to avoid
            // setting it recursively)
            this.config.attn_implementation = this._check_and_adjust_attn_implementation(this.config.attn_implementation,
                                                        is_init_check: true,
                                                        // We need to use this constant that is set through context manager as it cannot be forwarded in the model's __init__
                                                        allow_all_kernels: hub_kernels.ALLOW_ALL_KERNELS);

            // Check the experts implementation is supported, or set it if not yet set (on the internal attr, to avoid
            // setting it recursively)
            this.config.experts_implementation_internal = this._check_and_adjust_experts_implementation(this.config.experts_implementation);

            output_capturing.Utils._CAN_RECORD_REGISTRY[this.GetType().FullName] = this._can_record_outputs; // added for executorch support only
        }

        public virtual void registerComponents()
        {
            RegisterComponents();
        }

        public void post_init(bool? no_tie_weights = null)
        {
            // Attach the different parallel plans and tied weight keys to the top-most model, so that everything is
            // easily available.
            // this.init_parallel_plans(); ////to do

            if (this.can_generate())
            {
                if(this.config is not null)
                {
                    this.generationMixin ??= new GenerationMixin();

                    // `from_model_config` is a legacy behavior -- we shouldn't set generation flags in the model config
                    try
                    {
                        this.generationMixin.generation_config = GenerationConfig.from_model_config(this.config); ////????
                    }
                    catch (Exception ex)
                    {
                        this.generationMixin.generation_config = new GenerationConfig();
                    }
                }                
            }            

            // Current submodel should register its tied weights
            this.all_tied_weights_keys = this.get_expanded_tied_weights_keys(all_submodels: false);

            // Current submodel should register its `_keep_in_fp32_modules`
            this._keep_in_fp32_modules ??= new HashSet<string>();
            this._keep_in_fp32_modules_strict ??= new HashSet<string>();

            // Current submodel must register its `_no_split_modules`/`_skip_keys_device_placement` as well for device_map
            this._no_split_modules ??= new HashSet<string>();
            this._skip_keys_device_placement ??= new HashSet<string>();

            // Current submodel must register the `_keys_to_ignore_on_load_unexpected/missing`
            this._keys_to_ignore_on_load_unexpected ??= new HashSet<string>();
            this._keys_to_ignore_on_load_missing ??= new HashSet<string>();
            this._keys_to_ignore_on_save ??= new HashSet<string>();

            // Iterate over children only: as the final model is created, this is enough to gather the properties from all submodels.
            // This works because the way the `__init__` and `post_init` are called on all submodules is depth-first in the graph
            foreach (var (name, module) in this.named_modules())
            {
                // Always attach the keys of the children (if the children's config says to NOT tie, then it's empty)
                var tied_keys = module.getattr<Dictionary<string, string>>("all_tied_weights_keys", null);

                if (tied_keys.HasValue())
                {
                    this.all_tied_weights_keys.update(tied_keys.ToDictionary(item => $"{name}.{item.Key}", item => $"{name}.{item.Value}"));
                }

                // Record keep_in_fp_32 modules from the children as well
                var keep_fp32 = module.getattr<HashSet<string>>("_keep_in_fp32_modules", null);

                if (keep_fp32.HasValue())
                {
                    this._keep_in_fp32_modules.update(keep_fp32);
                }

                var keep_fp32_strict = module.getattr<HashSet<string>>("_keep_in_fp32_modules_strict", null);

                if (keep_fp32_strict.HasValue())
                {
                    this._keep_in_fp32_modules_strict.update(keep_fp32_strict);
                }

                // Record `_no_split_modules`/`_skip_keys_device_placement` from the children
                var no_split = module.getattr<HashSet<string>>("_no_split_modules", null);

                if (no_split.HasValue())
                {
                    this._no_split_modules.update(no_split);
                }

                var skip_keys = module.getattr<HashSet<string>>("_skip_keys_device_placement", null);

                if (skip_keys.HasValue())
                {
                    this._skip_keys_device_placement.update(skip_keys);
                }

                // Record `_keys_to_ignore_on_load_unexpected/missing` from the children - note that we do not add the name (prefix)
                // of the current module to the child's key, as this is matched by regex anyway and adding prefix could break the regex
                var ignore_unexpected = module.getattr<HashSet<string>>("_keys_to_ignore_on_load_unexpected", null);

                if (ignore_unexpected.HasValue())
                {
                    this._keys_to_ignore_on_load_unexpected.update(ignore_unexpected);
                }

                var ignore_missing = module.getattr<HashSet<string>>("_keys_to_ignore_on_load_missing", null);

                if (ignore_missing.HasValue())
                {
                    this._keys_to_ignore_on_load_missing.update(ignore_missing);
                }

                // This one is matched exactly, not by regex, so we need to add the prefix
                var ignore_save = module.getattr<HashSet<string>>("_keys_to_ignore_on_save", null);

                if (ignore_missing.HasValue())
                {
                    this._keys_to_ignore_on_save.update(ignore_save.Select(k => $"{name}.{k}").ToHashSet());
                }
            }

            // Maybe initialize the weights and tie the keys

            var noTieWeights = no_tie_weights ?? this.kwargs != null && this.kwargs.get<bool>("no_tie_weights", false);

            this.init_weights(noTieWeights);

            //this._backward_compatibility_gradient_checkpointing(); ////to do            
        }

        /// <summary>
        /// Instantiate a pretrained pytorch model from a pre-trained model configuration.
        /// 
        /// The model is set in evaluation mode by default using `model.eval()` (Dropout modules are deactivated). To train
        /// the model, you should first set it back in training mode with `model.train()`.
        /// </summary>
        /// <param name="pretrained_model_name_or_path"></param>
        /// <param name="model_args"></param>
        /// <param name="config"></param>
        /// <param name="cache_dir"></param>
        /// <param name="ignore_mismatched_sizes"></param>
        /// <param name="force_download"></param>
        /// <param name="local_files_only"></param>
        /// <param name="token"></param>
        /// <param name="revision"></param>
        /// <param name="use_safetensors"></param>
        /// <param name="weights_only"></param>
        /// <param name="fusion_config"></param>
        /// <param name="disable_mmap"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public static async Task<(PreTrainedModel, Dictionary<string, dynamic>)> from_pretrained(string pretrained_model_name_or_path,
                                                    dynamic model_args = null,
                                                    dynamic config = null,
                                                    string cache_dir = null,
                                                    bool ignore_mismatched_sizes = false,
                                                    bool force_download = false,
                                                    bool local_files_only = false,
                                                    dynamic token = null,
                                                    string revision = "main",
                                                    bool? use_safetensors = null,
                                                    bool weights_only = true,
                                                    Dictionary<string, dynamic> fusion_config = null,
                                                    bool? disable_mmap = null,
                                                    Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            bool hasConfig = config is not null;
            var state_dict = kwargs.pop("state_dict", null);
            var proxies = kwargs.pop("proxies", null);
            var output_loading_info = kwargs.pop("output_loading_info", false);
            var from_pipeline = generic.isTrueValue(kwargs.pop("_from_pipeline", null));
            var from_auto_class = kwargs.pop("_from_auto", false);
            var dtype = kwargs.pop("dtype", null);
            var torch_dtype = kwargs.pop("torch_dtype", null);  // kept for BC
            var device_map = kwargs.pop("device_map", null);
            var max_memory = kwargs.pop("max_memory", null);
            var offload_folder = kwargs.pop("offload_folder", null);
            var offload_buffers = kwargs.pop("offload_buffers", false);
            var quantization_config = kwargs.pop("quantization_config", null);
            var subfolder = kwargs.pop("subfolder", "");
            string commit_hash = kwargs.pop("_commit_hash", null);
            var variant = kwargs.pop("variant", null);
            var adapter_kwargs = (kwargs.pop("adapter_kwargs", new Dictionary<string, dynamic>()) as Dictionary<string, dynamic>).clone();
            var adapter_name = kwargs.pop("adapter_name", "default");
            var generation_config = kwargs.pop("generation_config", null);
            var gguf_file = kwargs.pop("gguf_file", null);
            DistributedConfig distributed_config = kwargs.pop("distributed_config", null) as DistributedConfig;
            var device_mesh = kwargs.pop("device_mesh", null);
            var tp_plan = kwargs.pop("tp_plan", null);
            var tp_size = kwargs.pop("tp_size", null);
            var trust_remote_code = kwargs.pop("trust_remote_code", null);
            var allow_all_kernels = kwargs.pop("allow_all_kernels", false);
            var use_kernels = kwargs.pop("use_kernels", false);
            var kernel_config = kwargs.pop("kernel_config", null);
            var key_mapping = kwargs.pop("key_mapping", null);

            // Not used anymore -- remove them from the kwargs
            foreach (var name in ArrayHelper.GetArray("mirror", "_fast_init", "low_cpu_mem_usage", "from_tf", "from_flax", "offload_state_dict"))
            {
                kwargs.pop(name, null);
            }

            // For BC on torch_dtype argument
            if (torch_dtype is not null)
            {
                dtype = dtype is not null ? dtype : torch_dtype;
            }

            if (dtype is null)
            {
                dtype = "auto";
            }

            if (constants.is_offline_mode() && !local_files_only)
            {
                local_files_only = true;
            }

            var download_kwargs = new Dictionary<string, dynamic>()
            {
                {"cache_dir", cache_dir},
                {"force_download", force_download},
                {"proxies", proxies},
                {"local_files_only", local_files_only},
                {"token", token},
                {"revision", revision},
                {"subfolder", subfolder}
            };

            var download_kwargs_with_commit = new Dictionary<string, dynamic>() { { "commit_hash", commit_hash } };

            download_kwargs_with_commit.update(download_kwargs);

            if (state_dict is not null && (pretrained_model_name_or_path is not null || gguf_file is not null))
            {
                throw new ValueError("`state_dict` cannot be passed together with a model name or a `gguf_file`. Use one of the two loading strategies.");
            }

            if (device_map == "auto" && (Environment.GetEnvironmentVariable("WORLD_SIZE") ?? "0") != "0")
            {
                LogHelper.LogInfo("You've set device_map=`auto` while triggering a distributed run with torchrun. This might lead to unexpected behavior. " +
                    "If your plan is to load the model on each device, you should set device_map={" +
                    ": PartialState().process_index} where PartialState comes from accelerate library");
            }

            var has_standalone_tp_args = tp_plan is not null || tp_size is not null;

            if (distributed_config is not null && has_standalone_tp_args)
            {
                throw new ValueError("Pass either `distributed_config` or the standalone `tp_plan`/`tp_size` arguments, not both. " +
                    "Set tensor-parallel options on `DistributedConfig` when using it.");
            }

            if (tp_plan is not null)
            {
                LogHelper.LogWarnning("Passing `tp_plan` directly to `from_pretrained` is deprecated and will be removed in v5.18. " +
                    "Pass it in `distributed_config=DistributedConfig(tp_plan=...)` instead.");
            }

            if (has_standalone_tp_args)
            {
                // For backwards compatibility, we still support passing `tp_plan` and `tp_size` directly to `from_pretrained`.
                distributed_config = new DistributedConfig() { tp_plan = tp_plan, tp_size = tp_size };
            }

            Type cls = kwargs.get("cls", typeof(PreTrainedConfig));

            if (distributed_config is not null)
            {
                var dis_result = DistributedMixin.prepare_distribute_model(distributed_config, device_mesh: device_mesh, device_map: device_map);

                distributed_config = dis_result.Item1;
                device_mesh = dis_result.Item2;
                device_map = dis_result.Item3;
            }

            if (gguf_file is not null && !import_utils.is_accelerate_available())
            {
                throw new ValueError("accelerate is required when loading a GGUF file `pip install accelerate`.");
            }

            adapter_kwargs ??= new Dictionary<string, dynamic>();

            var result = await PeftAdapterMixin.maybe_load_adapters(pretrained_model_name_or_path,
                download_kwargs: JsonConvert.DeserializeObject<DownloadKwargs>(JsonConvert.SerializeObject(download_kwargs_with_commit)),
                adapter_kwargs: adapter_kwargs);

            var _adapter_model_path = result.Item1;
            pretrained_model_name_or_path = result.Item2;
            adapter_kwargs = result.Item3;

            device_map = accerate.check_and_set_device_map(device_map);  // warn, error and fix the device map

            var user_agent = new Dictionary<string, dynamic>() { { "file_type", "model" }, { "framework", "pytorch" }, { "from_auto_class", from_auto_class } };

            if (from_pipeline is not null)
            {
                user_agent["using_pipeline"] = from_pipeline;
            }

            Dictionary<string, dynamic> model_kwargs = null;

            var constructors = cls.GetConstructors();

            ConstructorInfo constructorInfo = constructors.FirstOrDefault(item => item.GetParameters().Count() > 0);

            if (constructorInfo is null)
            {
                constructorInfo = constructors.FirstOrDefault();
            }

            var parameters = constructorInfo.GetParameters();
            var callingParameters = new List<object>();

            foreach (var parameter in parameters)
            {
                string name = parameter.Name;

                if (name == "config" && !kwargs.ContainsKey("config"))
                {
                    callingParameters.Add(config);
                }
                else if (kwargs.ContainsKey(name))
                {
                    callingParameters.Add(kwargs[name]);
                }
                else
                {
                    callingParameters.Add(parameter.DefaultValue ?? null);
                }
            }

            PreTrainedModel clsInstance = config is not null ? Activator.CreateInstance(cls, callingParameters.ToArray()) as PreTrainedModel :
                                          Activator.CreateInstance(cls) as PreTrainedModel;

            // Load config if we don't provide a configuration
            if (!(config is PreTrainedConfig))
            {
                var config_path = config is not null ? config : pretrained_model_name_or_path;

                Type config_class = clsInstance.config_class;

                if (config_class is null)
                {
                    throw new ValueError($"{cls.Name} does not define `config_class`; pass an explicit config to `from_pretrained`.");
                }

                kwargs["return_unused_kwargs"] = true;
                kwargs["gguf_file"] = gguf_file;
                kwargs["_from_auto"] = from_auto_class;
                kwargs["_from_pipeline"] = from_pipeline;

                dynamic cfg = null;

                if (config_class == typeof(PreTrainedConfig) || config_class.IsSubclassOf(typeof(PreTrainedConfig)))
                {
                    kwargs["cls"] = config_class;

                    cfg = await new PreTrainedConfig(kwargs: kwargs.clone()).from_pretrained(config_path,
                                cache_dir: download_kwargs.get<string>("cache_dir"),
                                force_download: download_kwargs.get<bool>("force_download"),
                                local_files_only: download_kwargs.get<bool>("local_files_only"),
                                token: download_kwargs.get<dynamic>("token"),
                                revision: download_kwargs.get<string>("revision"),
                                kwargs: kwargs.clone());

                    config = cfg.Item1;
                    model_kwargs = cfg.Item2;
                }
                else
                {
                    throw new NotSupportedException($"Not support for type:{config_class.Name}.");
                }

                if (model_kwargs.ContainsKey("gguf_file"))
                {
                    model_kwargs.pop("gguf_file");
                }

                commit_hash = model_kwargs.pop("_commit_hash", commit_hash);
            }
            else
            {
                config = ObjectHelper.Clone(config);
                model_kwargs = kwargs;
                commit_hash = (config as PreTrainedConfig).getattr("_commit_hash", commit_hash);
            }

            if (distributed_config is not null)
            {
                config.distributed_config = distributed_config;
            }

            download_kwargs_with_commit["commit_hash"] = commit_hash;

            // Because some composite configs call super().__init__ before instantiating the sub-configs, we need this call
            // to correctly redispatch recursively if the kwarg is provided
            if (kwargs.ContainsKey("attn_implementation"))
            {
                config.attn_implementation = kwargs.pop("attn_implementation");
            }

            if (kwargs.ContainsKey("experts_implementation"))
            {
                config.experts_implementation = kwargs.pop("experts_implementation");
            }

            var hf = auto.get_hf_quantizer(config, quantization_config, device_map, weights_only, user_agent, gguf_file: gguf_file);

            HfQuantizer hf_quantizer = hf.Item1;
            config = hf.Item2;
            device_map = hf.Item3;

            if (kernel_config is not null && !use_kernels)
            {
                LogHelper.LogWarnning("A kernel_config was provided but use_kernels is False; setting use_kernels=True automatically. To suppress this warning, explicitly set use_kernels to True.");

                use_kernels = true;
            }

            var checkpoints = await utils.modeling_utils.get_resolved_checkpoint_files(
                        pretrained_model_name_or_path: pretrained_model_name_or_path,
                        variant: variant,
                        gguf_file: gguf_file,
                        use_safetensors: use_safetensors,
                        download_kwargs: download_kwargs_with_commit,
                        user_agent: user_agent,
                        is_remote_code: clsInstance.is_remote_code(),
                        config: config as PreTrainedConfig
                );

            List<string> checkpoint_files = checkpoints.Item1;
            Dictionary<string, dynamic> sharded_metadata = checkpoints.Item2;

            var is_quantized = hf_quantizer is not null;

            if (gguf_file is not null)
            {
                ////to do
            }

            // Find the correct dtype based on current state
            var dtypeResult = _get_dtype(cls, dtype, checkpoint_files, config, sharded_metadata, state_dict, weights_only, hf_quantizer);
            config = dtypeResult.Item1;
            dtype = dtypeResult.Item2;

            config.name_or_path = pretrained_model_name_or_path;

            // Overwrite `config.fusion_config` if it is provided.
            if (fusion_config is not null)
            {
                config.fusion_config = ObjectHelper.Clone(fusion_config);
            }

            // Register fusion patches
            fusion_config = (config as PreTrainedConfig).getattr<dynamic>("fusion_config", null);

            if (fusion_config is not null)
            {
                ////to do
            }

            // Kernel patches: single-layer replacement (stateful __init__) then fusions.
            if (kernel_config is not null && use_kernels)
            {
                ////to do
            }

            //var model_init_context = clsInstance.get_init_context(cls, dtype, is_quantized, utils.modeling_utils.is_ds_init_called, allow_all_kernels);

            config = ObjectHelper.Clone(config); // We do not want to modify the config inplace in from_pretrained.

            var defaultDevice = torch.get_default_device();

            PreTrainedModel model = null;

            try
            {
                torch.set_default_device(torch.device("meta"));

                model_kwargs ??= new Dictionary<string, dynamic>();
                model_kwargs["no_tie_weights"] = true;
                model_kwargs["to_device"] = "cpu";

                model = Activator.CreateInstance(cls, config, model_args, model_kwargs) as PreTrainedModel;

                model_kwargs["no_tie_weights"] = false;

                //patch_output_recorders(model); ////to do

                if (hf_quantizer is not null) // replace module with quantized modules (does not touch weights)
                {
                    ////to do
                }

                if (gguf_file is not null)
                {
                    ////to do
                }
            }
            finally
            {
                torch.set_default_device(defaultDevice);
            }

            // Create the dtype_plan to potentially use the `keep_in_fp32` flags (this needs to be called on the already
            // instantiated model, as the flags can be modified by instances sometimes)
            var dtype_plan = model._get_dtype_plan(dtype);

            // Obtain the weight conversion mapping for this model if any are registered and apply to all submodels recursively
            var weight_conversions = conversion_mapping.get_model_conversion_mapping(model, key_mapping, hf_quantizer);

            model = clsInstance.maybe_distribute_model(cls, model, distributed_config, device_mesh);

            // Prepare the full device map
            if (device_map is not null)
            {
                device_map = accerate.get_device_map(model, device_map, max_memory, hf_quantizer);
            }

            // Finalize model weight initialization
            var load_config = new LoadStateDictConfig()
            {
                pretrained_model_name_or_path = pretrained_model_name_or_path,
                ignore_mismatched_sizes = ignore_mismatched_sizes,
                sharded_metadata = sharded_metadata,
                device_map = device_map,
                disk_offload_folder = offload_folder,
                offload_buffers = offload_buffers,
                dtype = dtype,
                dtype_plan = dtype_plan,
                hf_quantizer = hf_quantizer,
                device_mesh = device_mesh,
                weights_only = weights_only,
                weight_mapping = weight_conversions,
                use_safetensors = use_safetensors,
                download_kwargs = download_kwargs,
                disable_mmap = disable_mmap
            };

            var preModel = await clsInstance.load_pretrained_model(cls, model, state_dict, checkpoint_files, load_config, config: config);

            var loading_info = preModel.Item1;
            var disk_offload_index = preModel.Item2;

            loading_info = await clsInstance.finalize_model_loading(model, load_config, loading_info);

            model.eval();  // Set model in evaluation mode to deactivate Dropout modules by default

            model.set_use_kernels(use_kernels, kernel_config);

            // If it is a model with generation capabilities, attempt to load generation files (generation config,
            // custom generate function)
            if (hasConfig && model.can_generate(cls) && gguf_file is null)
            {
                GenerativePreTrainedModel gmodel = new GenerativePreTrainedModel() { model = model, generation_config = model.generationMixin.generation_config };

                await model.generationMixin.adjust_generation_fn(
                    gmodel,
                    generation_config,
                    from_auto_class,
                    from_pipeline,
                    pretrained_model_name_or_path,
                    cache_dir: download_kwargs.get<string>("cache_dir"),
                    force_download: download_kwargs.get<bool>("force_download"),
                    proxies: download_kwargs.get<dynamic>("proxies"),
                    local_files_only: download_kwargs.get<bool>("local_files_only"),
                    token: download_kwargs.get<dynamic>("token"),
                    revision: download_kwargs.get<string>("revision"),
                    subfolder: download_kwargs.get<string>("subfolder"),
                    trust_remote_code: trust_remote_code,
                    kwargs: kwargs
                );
            }

            // If the device_map has more than 1 device or disk offloading: dispatch model with hooks
            if (device_map is not null)
            {
                if ((device_map.Values.ToHashSet().Count) > 1 || device_map.Values.Contains("disk"))
                {
                    ////to do
                }
            }

            if (hf_quantizer is not null)
            {
                model.hf_quantizer = hf_quantizer;

                hf_quantizer.postprocess_model(model); // usually a no-op but sometimes needed, e.g to remove the quant config when dequantizing
            }

            if (_adapter_model_path is not null)
            {
                if (token is not null)
                {
                    adapter_kwargs["token"] = token;
                }

                //loading_info = model.load_adapter(); ////to do
            }

            if (output_loading_info)
            {
                return (model, loading_info.to_dict());
            }

            return (model, null);
        }

        /// <summary>
        /// Perform the actual loading of some checkpoints into a `model`, by reading them from disk and dispatching them accordingly.
        /// </summary>
        /// <param name="model"></param>
        /// <param name="state_dict"></param>
        /// <param name="checkpoint_files"></param>
        /// <param name="expected_keys"></param>
        /// <returns></returns>
        public async Task<(LoadStateDictInfo loading_info, Dictionary<string, dynamic> disk_offload_index)>
            load_pretrained_model(Type cls, PreTrainedModel model, Dictionary<string, torch.Tensor> state_dict = null,
                                  List<string> checkpoint_files = null, LoadStateDictConfig load_config = null, List<string> expected_keys = null, PreTrainedConfig config = null)
        {
            var hf_quantizer = load_config.hf_quantizer;
            var is_quantized = load_config.is_quantized;
            var is_hqq_or_quark = hf_quantizer is not null && ArrayHelper.GetArray(QuantizationMethod.HQQ, QuantizationMethod.QUARK).Contains(hf_quantizer.quantization_config.quant_method);

            // Model's definition arriving here is final (TP hooks added, quantized layers replaces)
            expected_keys = expected_keys is null ? model.state_dict().Keys.ToList() : expected_keys;

            // verify_tp_plan(expected_keys, getattr(model, "_tp_plan", None)); ////to do

            // This offload index if for params explicitly on the "disk" in the device_map
            Dictionary<string, dynamic> disk_offload_index = null;

            // Prepare parameters offloading if needed
            if (load_config.device_map is not null && load_config.device_map.Values.Contains("disk"))
            {
                disk_offload_index = accerate.accelerate_disk_offload(model,
                                                load_config.disk_offload_folder,
                                                checkpoint_files,
                                                load_config.device_map,
                                                load_config.sharded_metadata,
                                                load_config.weight_mapping);
            }

            // Warmup cuda to load the weights much faster on devices
            if (load_config.device_map is not null && !is_hqq_or_quark)
            {
                var expanded_device_map = accerate.expand_device_map(load_config.device_map, expected_keys);

                utils.modeling_utils.caching_allocator_warmup(model, expanded_device_map, load_config.hf_quantizer);
            }

            var error_msgs = new List<string>();
            Dictionary<string, torch.Tensor> merged_state_dict = null;
            LoadStateDictInfo loading_info = null;

            if (deepspeed.is_deepspeed_zero3_enabled() && !is_quantized)
            {
                if (state_dict is null)
                {
                    merged_state_dict = new Dictionary<string, torch.Tensor>();

                    foreach (var ckpt_file in checkpoint_files)
                    {
                        merged_state_dict.update(utils.modeling_utils.load_state_dict(model, ckpt_file, map_location: "cpu", weights_only: load_config.weights_only, disable_mmap: load_config.disable_mmap, config: config));
                    }

                    state_dict = merged_state_dict;
                }

                var z3Result = deepspeed.load_state_dict_into_zero3_model(model, state_dict, load_config);

                error_msgs = z3Result.Item1;
                var missing_keys = z3Result.Item2;

                // This is not true but for now we assume only best-case scenario with deepspeed, i.e. perfectly matching checkpoints
                loading_info = new LoadStateDictInfo()
                {
                    missing_keys = missing_keys,
                    error_msgs = error_msgs,
                    unexpected_keys = new HashSet<string>(),
                    mismatched_keys = new HashSet<(string, List<long>, List<long>)>(),
                    conversion_errors = { },
                    skipped_pp_keys = new HashSet<string>(),
                };
            }
            else
            {
                var all_pointer = new HashSet<Dictionary<string, dynamic>>();

                if (state_dict is not null)
                {
                    merged_state_dict = state_dict;
                }
                //else if (checkpoint_files is not null && checkpoint_files[0].EndsWith(".safetensors") && state_dict is null)
                //{
                //    merged_state_dict = new Dictionary<string, Tensor>();

                //    foreach (var file in checkpoint_files)
                //    {
                //        if (load_config.disable_mmap == true && utils.modeling_utils.is_on_hf_mount(file))
                //        {
                //            merged_state_dict.update(utils.modeling_utils.safe_load_bytes(File.ReadAllBytes(file)));

                //            continue;
                //        }

                //        var is_mps = load_config.device_map is not null && load_config.device_map.Values.Any(d => (d is torch.Device) ? (d as torch.Device).type.ToString().ToLower() : d.ToString() == "mps");

                //        // Use pread on MPS (mmap incompatible) and Windows (mmap reserves
                //        // copy-on-write commit charge for the entire file, exhausting memory
                //        // for large multi-shard checkpoints).
                //        string backend = null;
                //        string device = null;

                //        if (is_mps)
                //        {
                //            backend = "pread";
                //            device = "mps";
                //        }
                //        else if (FileHelper.IsNT())
                //        {
                //            backend = "pread";
                //            device = "cpu";
                //        }
                //        else
                //        {
                //            backend = "mmap";
                //            device = "cpu";
                //        }

                //        Dictionary<string, dynamic> file_pointer = new Dictionary<string, dynamic>();// safe_open(file, framework : "pt", device : device, backend : backend); ////to do

                //        all_pointer.Add(file_pointer);

                //        foreach (var k in file_pointer.Keys)
                //        {
                //            merged_state_dict[k] = null; //  file_pointer.get_slice(k); // don't materialize yet
                //        }
                //    }
                //}
                // Checkpoints are .bin
                else if (checkpoint_files is not null)
                {
                    merged_state_dict = new Dictionary<string, torch.Tensor>();

                    foreach (var ckpt_file in checkpoint_files)
                    {
                        merged_state_dict.update(utils.modeling_utils.load_state_dict(model, ckpt_file, disable_mmap: load_config.disable_mmap, config: config));
                    }
                }
                else
                {
                    if (config.LocalModelDatFilePath is null || !File.Exists(config.LocalModelDatFilePath))
                    {
                        throw new ValueError("Neither a state dict nor checkpoint files were found.");
                    }
                }

                (loading_info, disk_offload_index) = await CoreModelLoading.convert_and_load_state_dict_in_model(
                                                model: model,
                                                state_dict: merged_state_dict,
                                                load_config: load_config,
                                                disk_offload_index: disk_offload_index);

                // finally close all opened file pointers
                foreach (var k in all_pointer)
                {
                    ////to do
                }
            }

            return (loading_info, disk_offload_index);
        }

        /// <summary>
        /// Create the dtype_plan describing modules/parameters that should use the `keep_in_fp32` flag."""
        /// </summary>
        /// <param name="dtype"></param>
        /// <returns></returns>
        private Dictionary<HashSet<string>, torch.ScalarType> _get_dtype_plan(torch.ScalarType dtype)
        {
            var dtype_plan = new Dictionary<HashSet<string>, torch.ScalarType>();

            // The _keep_in_fp32_modules flag is only used to avoid bf16 -> fp16 casting precision issues. It was introduced
            // in case of force loading a model that should stay in bf16 in fp16
            // See https://github.com/huggingface/transformers/issues/20287 for details.
            if (this._keep_in_fp32_modules is not null && dtype == torch.float16)
            {
                dtype_plan.Add(this._keep_in_fp32_modules, torch.float32);
            }

            // The _keep_in_fp32_modules_strict was introduced to always force upcast to fp32, for both fp16 and bf16
            if (this._keep_in_fp32_modules_strict is not null && ArrayHelper.GetArray(torch.float16, torch.bfloat16).Contains(dtype))
            {
                dtype_plan.Add(this._keep_in_fp32_modules_strict, torch.float32);
            }

            return dtype_plan;
        }

        public dynamic get_init_context(Type cls, torch.ScalarType dtype, bool is_quantized, bool is_ds_init_called, bool? allow_all_kernels)
        {
            Action<torch.ScalarType, string> local_torch_dtype = (dtype, name) => utils.modeling_utils.local_torch_dtype(dtype, cls.Name);

            // Need to instantiate with correct dtype
            var init_contexts = new List<Delegate>() { local_torch_dtype /*,  monkey_patching.apply_patches()*/ }; ////to do

            // Needed as we cannot forward the `allow_all_kernels` arg in the model's __init__
            if (allow_all_kernels == true)
            {
                //init_contexts.Add(allow_all_hub_kernels()); ////to do
            }

            if (deepspeed.is_deepspeed_zero3_enabled())
            {
                ////to do
            }
            else
            {
                // meta_device_safe_creation_ops patches torch.linspace to default to CPU
                // so that custom models calling .item() during __init__ (e.g. drop-path
                // schedules) don't crash on meta tensors.

                Action<string> setDevice = (name) => torch.device("meta");

                init_contexts.AddRange([setDevice/*, init.meta_device_safe_creation_ops()*/]); ////to do
            }

            return init_contexts;
        }

        /// <summary>
        /// Find the correct `dtype` to use based on provided arguments. Also update the `config` based on the
        /// inferred dtype. We do the following:
        /// 1. If dtype is "auto", we try to read the config, else auto-detect dtype from the loaded state_dict, by checking
        /// its first weights entry that is of a floating type -we assume all floating dtype weights are of the same dtype
        /// 2.Else, use the dtype provided as a dict or str
        /// </summary>
        /// <param name="dtype"></param>
        /// <param name="checkpoint_files"></param>
        /// <param name="sharded_metadata"></param>
        /// <param name="weights_only"></param>
        /// <param name=""></param>
        /// <returns></returns>
        private static (PreTrainedConfig, torch.ScalarType) _get_dtype(Type cls, dynamic dtype, List<string> checkpoint_files, PreTrainedConfig config, Dictionary<string, dynamic> sharded_metadata, Dictionary<string, torch.Tensor> state_dict, bool weights_only, HfQuantizer hf_quantizer)
        {
            var is_sharded = sharded_metadata is not null;

            if (dtype is not null)
            {
                if (dtype is string str)
                {
                    if (str == "auto")
                    {
                        if (config.dtype is not null)
                        {
                            dtype = config.dtype;

                            LogHelper.LogInfo($"Will use dtype={dtype} as defined in model's config object");
                        }
                        else
                        {
                            if (is_sharded && sharded_metadata.ContainsKey("dtype"))
                            {
                                dtype = sharded_metadata["dtype"];
                            }
                            else if (checkpoint_files is not null && checkpoint_files[0]?.EndsWith(".gguf") == true)
                            {
                                dtype = null;
                            }
                            else
                            {
                                var defaultDevice = torch.get_default_device();

                                try
                                {
                                    if (defaultDevice.type != DeviceType.META)
                                    {
                                        torch.set_default_device(torch.device("meta"));
                                    }

                                    var constructors = cls.GetConstructors();

                                    var constructorWithParameter = cls.GetConstructors().FirstOrDefault(item => item.GetParameters().Count() > 0);

                                    PreTrainedModel model = null;

                                    var parameters = constructorWithParameter.GetParameters();

                                    List<object> callingParameters = new List<object>();

                                    foreach (var parameter in parameters)
                                    {
                                        var type = parameter.ParameterType;

                                        if (parameter.Name == "kwargs" && TypeHelper.IsDictionary(type))
                                        {
                                            callingParameters.Add(new Dictionary<string, dynamic>() { { "prevent_post_init", true } });
                                        }
                                        else
                                        {
                                            if (type == typeof(PreTrainedConfig) || type.IsSubclassOf(typeof(PreTrainedConfig)))
                                            {
                                                callingParameters.Add(config ?? new PreTrainedConfig(new Dictionary<string, dynamic>()));
                                            }
                                            else
                                            {
                                                callingParameters.Add(ValueHelper.GetValue(parameter.DefaultValue) ?? null);
                                            }
                                        }
                                    }

                                    model = Activator.CreateInstance(cls, callingParameters.ToArray()) as PreTrainedModel;

                                    state_dict = utils.modeling_utils.load_state_dict(model, checkpoint_files?[0], map_location: "meta", weights_only: weights_only, config: config);

                                    dtype = utils.modeling_utils.get_state_dict_dtype(state_dict);
                                }
                                catch (Exception ex)
                                {

                                }
                                finally
                                {
                                    torch.set_default_device(defaultDevice);
                                }
                            }

                            if (dtype is not null)
                            {
                                LogHelper.LogInfo("Since the `dtype` attribute can't be found in model's config object, " +
                                    $"will use dtype={dtype} as derived from model's weights");
                            }
                        }
                    }
                }
                else if (!(ObjectHelper.IsDictionary(dtype) || dtype.GetType() != typeof(ScalarType)))
                {
                    throw new ValueError($"`dtype` can be one of: `torch.dtype`, `'auto'`, a string of a valid `torch.dtype` or a `dict` with valid `dtype` " +
                        $"for each sub-config in composite configs, but received {dtype}");
                }
            }
            else
            {
                // set torch.get_default_dtype() (usually fp32) as the default dtype if `None` is provided
                dtype = torch.get_default_dtype();
            }

            torch.ScalarType main_dtype = torch.ScalarType.Float32;

            if (ObjectHelper.IsDictionary(dtype))
            {
                main_dtype = dtype.get("", torch.get_default_dtype());

                LogHelper.LogWarnning("Using different dtypes per module is deprecated and will be removed in future versions " +
                    "Setting different dtypes per backbone model might cause device errors downstream, therefore " +
                    $"setting the dtype={main_dtype} for all modules.");
            }
            else
            {
                ScalarType dt = torch.ScalarType.Float32;

                if (dtype is string str)
                {
                    if (str != "auto" && Enum.TryParse(typeof(torch.ScalarType), str, out var t))
                    {
                        dt = (torch.ScalarType)t;
                    }
                }
                else if (dtype is long or int)
                {
                    dt = (ScalarType)dtype;
                }
                else if (dtype is ScalarType)
                {
                    dt = dtype;
                }

                main_dtype = dt;
            }

            if (hf_quantizer is not null)
            {
                ////to do
            }

            // Set it on the config and subconfigs
            config.dtype = main_dtype;

            foreach (var sub_config_key in config.sub_configs.Keys)
            {
                var sub_config = config.getattr<PreTrainedConfig>(sub_config_key);

                sub_config.dtype = main_dtype;
            }

            return (config, main_dtype);
        }

        public nn.Module to(List<dynamic> args, Dictionary<string, dynamic> kwargs)
        {
            // For BNB/GPTQ models, we prevent users from casting the model to another dtype to restrict unwanted behaviours.
            // the correct API should be to load the model with the desired dtype directly through `from_pretrained`.
            var dtype_present_in_args = kwargs.ContainsKey("dtype");

            if (!dtype_present_in_args)
            {
                if (args != null)
                {
                    foreach (var arg in args)
                    {
                        if (arg is torch.Device)
                        {
                            dtype_present_in_args = true;
                            break;
                        }
                    }
                }
            }

            if (this.getattr<string>("quantization_method", null) == QuantizationMethod.HQQ)
            {
                ////to do
            }

            if (dtype_present_in_args && this.getattr<string>("quantization_method", null) == QuantizationMethod.QUARK)
            {
                throw new ValueError("Casting a Quark quantized model to a new `dtype` is not supported.");
            }

            // Checks if the model has been loaded in 4-bit or 8-bit with BNB
            if (this.getattr<string>("quantization_method", null) == QuantizationMethod.BITS_AND_BYTES)
            {
                if (dtype_present_in_args)
                {
                    throw new ValueError("You cannot cast a bitsandbytes model in a new `dtype`. Make sure to load the model using `from_pretrained` using the" +
                        " desired `dtype` by passing the correct `dtype` argument.");
                }

                if (this.getattr<bool>("is_loaded_in_8bit", false) && !import_utils.is_bitsandbytes_available("0.48"))
                {
                    throw new ValueError("You need to install `pip install bitsandbytes>=0.48.0` if you want to move a 8-bit model across devices using to().");
                }
            }
            else if (this.getattr<string>("quantization_method", null) == QuantizationMethod.GPTQ)
            {
                if (dtype_present_in_args)
                {
                    throw new ValueError("You cannot cast a GPTQ model in a new `dtype`. Make sure to load the model using `from_pretrained` using the desired" +
                        " `dtype` by passing the correct `dtype` argument.");
                }
            }

            return base._to(torch.ScalarType.Float32, true);
        }

        /// <summary>
        /// Return whether the current model is custom code, i.e. code loaded from the hub, or class that we just registered via `register_for_auto_class`.
        /// </summary>
        /// <param name="cls"></param>
        /// <returns></returns>
        public bool is_remote_code()
        {
            return this._auto_class is not null;
        }

        public PreTrainedModel maybe_distribute_model(Type cls, PreTrainedModel model, DistributedConfig config, string device_mesh)
        {
            return DistributedMixin.maybe_distribute_model(cls, model, config, device_mesh);
        }

        /// <summary>
        /// Return the expanded tied weight keys (in case they contain modules or regex patterns) for only the current
        /// model, or recursively for all submodels if `all_submodels=True` (i.e. it will re-check the config values for all
        /// submodels).
        /// </summary>
        /// <param name="all_submodels"></param>
        /// <returns></returns>
        public Dictionary<string, string> get_expanded_tied_weights_keys(bool all_submodels = false)
        {
            var expanded_tied_weights = new Dictionary<string, string>();

            if (all_submodels)
            {
                ////to do
            }

            var tied_mapping = this._tied_weights_keys;

            // If the config does not specify any tying, return empty dict
            // NOTE: not all modules have `tie_word_embeddings` attr, for example vision-only
            // modules do not have any word embeddings!
            var tie_word_embeddings = this.config.getattr("tie_word_embeddings", false);

            if (!tie_word_embeddings)
            {
                return new Dictionary<string, string>();
            }
            // If None, return empty dict
            else if (tied_mapping is null)
            {
                return new Dictionary<string, string>();
            }

            // Short-cut for the most common cases: if the tied weights mapping only contains already expanded params,
            //common_case_regex = re.compile(r"^[A-Za-z0-9_\.]+(weight)|(bias)$") return it directly (the regex matches names containing only letters, numbers, dots, and underscores to make
            //common_case_regex = re.compile(r"^[A-Za-z0-9_\.]+(weight)|(bias)$") sure it does not contain a regex pattern, and finishing by "bias" or "weight" to make sure it's not a module)
            var common_case_regex = @"^[A-Za-z0-9_\.]+(weight)|(bias)$";

            if (tied_mapping.Keys.Union(tied_mapping.Values).All(k => Regex.IsMatch(k, common_case_regex)))
            {
                return tied_mapping.clone();
            }

            var all_param_names = this.named_parameters().Select(item => item.name).Union(this.named_buffers().Select(item => item.name));

            foreach (var item in tied_mapping)
            {
                var target_name = item.Key;
                var source_name = item.Value;

                target_name = "^" + target_name;
                source_name = "^" + source_name;

                var source_params = all_param_names.Where(x => Regex.IsMatch(x, source_name)).OrderBy(item => item, StringComparison.OrdinalIgnoreCase.WithNaturalSort()).ToArray();
                var target_params = all_param_names.Where(x => Regex.IsMatch(x, source_name)).OrderBy(item => item, StringComparison.OrdinalIgnoreCase.WithNaturalSort()).ToArray();

                if (!(source_params.Length > 0) || !(target_params.Length > 0) || target_params.Length % source_params.Length != 0)
                {
                    throw new ValueError($"There is an issue with your definition of `tie_weights_keys` for {source_name}:{target_name}. " +
                        $"We found {source_params.ToFridenlyString()} to tie into {target_params.ToFridenlyString()}");
                }

                // we cycle source as it should be dispatch in many target if regex
                foreach (var (target_n, source_n) in target_params.Zip(source_params.Cycle(), (first, second) => (first, second)))
                {
                    // If the source is already registered as a target, use the original corresponding source. This should never
                    // happen in general, but some models such as `d_fine` have complicated regex patterns, so it end up being
                    // the case for simplicity of the regexes. Fix it silently here
                    if (expanded_tied_weights.Keys.Contains(source_n))
                    {
                        // Use original source instead of having keys both as source and targets
                        expanded_tied_weights[target_n] = expanded_tied_weights[source_n];
                    }
                    // Usual case, everything is already correct
                    else
                    {
                        expanded_tied_weights[target_n] = source_n;
                    }

                }
            }

            return expanded_tied_weights;
        }

        /// <summary>
        /// Initialize and tie the weights if needed. If using a custom `PreTrainedModel`, you need to implement any
        /// initialization logic in `_init_weights`.
        /// </summary>
        public void init_weights(bool no_tie_weights = false)
        {
            if (utils.modeling_utils.get_torch_context_manager_or_global_device().type != torch.device("meta").type)
            {
                // Initialize weights
                this.initialize_weights();
            }

            // Tie weights needs to be called here, but it can use the pre-computed `all_tied_weights_keys`
            if (!no_tie_weights)
            {
                Task.Run(async () => this.tie_weights(recompute_mapping: false)).GetAwaiter().GetResult();
            }
        }

        /// <summary>
        /// Initialize the weights. This is quite general on purpose, in the spirit of what we usually do. For more complex
        /// initialization scheme, it should be overridden by the derived `PreTrainedModel` class. In case a model adds an explicit
        /// `nn.Parameter`, this method should also be overridden in order to initialize it correctly.
        /// </summary>
        /// <param name=""></param>
        protected virtual void _init_weights(nn.Module module)
        {
            using (torch.no_grad())
            {
                string moduleName = module.GetName();
                float? std = null;

                if (this.config.hasattr("initializer_range"))
                {
                    std = this.config.getattr<float?>("initializer_range", 0.02f);
                }
                else if (this.config.hasattr("init_std"))
                {
                    std = this.config.getattr<float?>("init_std");
                }
                else if (this.config.hasattr("initializer_factor"))
                {
                    std = this.config.getattr<float?>("initializer_factor");
                }
                else
                {
                    // 0.02 is the standard default value across the library
                    std = this.config.get_text_config().getattr<float?>("initializer_range", 0.02f);
                }

                if (module is Linear or Conv1d or Conv2d or Conv3d or ConvTranspose1d or ConvTranspose2d)
                {
                    var weight = (module is ParametrizedConv1d) ? module.getattr<Tensor>("weight", null) : module.getattr<Parameter>("weight", null);
                    var bias = module.getattr<Parameter>("bias", null);

                    if (!weight.is_hf_initialized)
                    {
                        if (module is ParametrizedConv1d pc) // ignore
                        {

                        }
                        else
                        {
                            if (weight is not null)
                            {
                                torch.nn.init.normal_(weight, mean: 0.0f, std: std.Value);
                            }

                            if (bias is not null)
                            {
                                torch.nn.init.zeros_(bias);
                            }
                        }
                    }
                }
                else if (module is LSTM)
                {
                    foreach (var (name, param) in module.named_parameters())
                    {
                        if (param.is_hf_initialized)
                        {
                            continue;
                        }

                        if (name.Contains("weight"))
                        {
                            torch.nn.init.xavier_uniform_(param);
                        }
                        else if (name.Contains("bias"))
                        {
                            torch.nn.init.constant_(param, 0.0f);
                        }
                    }
                }
                else if (module is Embedding ebd)
                {
                    if (!ebd.weight.is_hf_initialized)
                    {
                        torch.nn.init.normal_(ebd.weight, mean: 0.0, std: std.Value);

                        // Here we need the check explicitly, as we slice the weight in the `zeros_` call, so it looses the flag
                        long? padding_idx = ebd.getattr<long?>("padding_idx", null);

                        if (padding_idx is not null && !ebd.weight.is_hf_initialized)
                        {
                            torch.nn.init.zeros_(ebd.weight[padding_idx]);
                        }
                    }
                }
                else if (module is MultiheadAttention mua)
                {
                    // This uses torch's original init
                    mua.reset_parameters();
                }
                // We cannot use `isinstance` on the RMSNorms or LayerNorms, as they usually are custom modules which change names
                // between modelings (because they are prefixed with the model name)
                else if ((module is GroupNorm or BatchNorm1d or BatchNorm2d or BatchNorm3d)
                       || (moduleName.Contains("LayerNorm") || (moduleName.Contains("RMSNorm"))))
                {
                    var weight = module.getattr<Parameter>("weight", null);
                    var bias = module.getattr<Parameter>("bias", null);

                    // Norms can exist without weights (in which case they are None from torch primitives)
                    if (weight is not null && !weight.is_hf_initialized)
                    {
                        torch.nn.init.ones_(weight);
                    }

                    if (bias is not null && !bias.is_hf_initialized)
                    {
                        torch.nn.init.zeros_(bias);
                    }

                    // And the potential buffers for the BatchNorms
                    var running_mean = module.getattr<Tensor>("running_mean");

                    if (running_mean is not null && !running_mean.is_hf_initialized)
                    {
                        var running_var = module.getattr<Tensor>("running_var");
                        var num_batches_tracked = module.getattr<Tensor>("num_batches_tracked");

                        torch.nn.init.zeros_(running_mean);
                        torch.nn.init.ones_(running_var);
                        torch.nn.init.zeros_(num_batches_tracked);
                    }
                }
                // This matches all the usual RotaryEmbeddings modules
                else if (moduleName.Contains("RotaryEmbedding") && module.hasattr("original_inv_freq"))
                {
                    // Default and vision axial rope are defined in modeling files, only one can be defined at a time!
                    var rope_init_fn_with_self = new Dictionary<string, Delegate>()
                    {
                        { "axial", module.getattr<Delegate>("compute_axial_rope_parameters", null) },
                        { "default", module.getattr<Delegate>("compute_default_rope_parameters", null) }
                    };

                    rope_init_fn_with_self.update(utils.modeling_rope_utils.ROPE_INIT_FUNCTIONS);

                    string rope_type = module.getattr<string>("rope_type");

                    //var rope_fn = rope_init_fn_with_self[rope_type]; ////to do
                    //var (buffer_value, _) = rope_fn(module.config);
                    //torch.nn.init.copy_(module.inv_freq, buffer_value);
                    //torch.nn.init.copy_(module.original_inv_freq, buffer_value);
                }
            }
        }

        /// <summary>
        /// This is equivalent to calling `this.apply(this._initialize_weights)`, but correctly handles composite models.
        /// This function dynamically dispatches the correct `init_weights` function to the modules as we advance in the
        /// module graph along the recursion. It can handle an arbitrary number of sub-models. Without it, every composite
        /// is extremely error prone and inefficient.
        /// </summary>
        public void initialize_weights()
        {
            using (torch.no_grad())
            {
                var smart_apply = this.smart_apply;

                if (smart_apply == null)
                {
                    // This function is equivalent to `torch.nn.Module.apply`, except that it dynamically adjust the function
                    // to apply as we go down the graph

                    this.smart_apply = (module, fn, is_custom_code) =>
                    {
                        foreach (var child in module.children())
                        {
                            // We found a sub-model: recursively dispatch its own init function now!
                            if (child is PreTrainedModel ptm)
                            {
                                this.smart_apply(child, ptm._initialize_weights, is_custom_code);
                            }
                            else
                            {
                                this.smart_apply(child, fn, is_custom_code);
                            }
                        }

                        fn(module, is_custom_code);

                        return module;
                    };
                }

                // `getattr(this, ...)` returns a bound method, so `this` is already provided as the receiver.
                this.smart_apply(this, this._initialize_weights, this.is_custom_code());
            }
        }

        /// <summary>
        /// Initialize the weights if they are not already initialized.
        /// </summary>
        /// <param name="module"></param>
        /// <param name="is_custom_code"></param>
        /// <returns></returns>
        private void _initialize_weights(nn.Module module, bool is_custom_code = false)
        {
            if (module.is_hf_initialized)
            {
                return;
            }

            // This check is for remote code that does NOT use either `torch.init` or `transformers.initialization` in `_init_weights`
            // which allow to check the flag directly on param. As they don't and write the params in-place, params would be reinitialized
            // otherwise
            if (is_custom_code
                && module.parameters().All(param => param.getattr<bool>("is_hf_initialized", false))
                && module.buffers().Where(item => item is not null).All(buffer => buffer.getattr<bool>("is_hf_initialized", false))
              )
            {
                module.is_hf_initialized = true;
                return;
            }

            this._init_weights(module);

            module.is_hf_initialized = true;
        }

        protected void _tie_weights(HashSet<string> missing_keys = null, bool recompute_mapping = true)
        {
            // In this case, the keys stored in `all_tied_weights_keys` are already correct
            Dictionary<string, string> dict_tied_keys = null;

            if (!recompute_mapping)
            {
                dict_tied_keys = this.all_tied_weights_keys;
            }
            else
            {
                dict_tied_keys = this.get_expanded_tied_weights_keys(all_submodels: true);
            }

            var tied_keys = dict_tied_keys.Select(item => (item.Key, item.Value)).ToList();

            int i = 0;

            foreach (var item in tied_keys)
            {
                var target_param_name = item.Key;
                var source_param_name = item.Value;
                dynamic source_param = null;
                bool remove_from_missing = false;

                // This is `from_pretrained` -> let's check symmetrically in case the source key is not present
                if (missing_keys.HasValue())
                {
                    remove_from_missing = true;
                    var source_is_there = !missing_keys.Contains(source_param_name);
                    var target_is_there = !missing_keys.Contains(target_param_name);

                    // Both are already present -> it means the config is wrong and do not reflect the actual
                    // checkpoint -> let's raise a warning and NOT tie them
                    if (source_is_there && target_is_there)
                    {
                        source_param = this.get_parameter(source_param_name);
                        var target_param = this.get_parameter(target_param_name);

                        // Skip check if both are disk offloaded. Tied tensors always
                        // share the same offload device as per `infer_auto_device_map`
                        if (source_param.device.type == DeviceType.META && target_param.device.type == DeviceType.META)
                        {
                            continue;
                        }

                        // If both are present, check if the weights are exactly similar, and only tie in this case
                        // This check is important, as torch `.bin` checkpoints always contain both keys, referencing the same storage
                        if (!torch.equal(source_param, target_param).item<bool>())
                        {
                            LogHelper.LogWarnning($"The tied weights mapping and config for this model specifies to tie {source_param_name} to " +
                                $"{target_param_name}, but both are present in the checkpoints with different values, so we will NOT " +
                                "tie them. You should update the config with `tie_word_embeddings=False` to silence this warning.");
                        }

                        // Remove from internal attribute to correctly reflect actual tied weights
                        this.all_tied_weights_keys.pop(target_param_name);

                        // Skip to next iteration
                        continue;
                    }
                    // We're missing the source but we have the target -> we swap them, tying the parameter that exists
                    else if (!source_is_there && target_is_there)
                    {
                        (target_param_name, source_param_name) = (source_param_name, target_param_name);
                    }
                    // Both are missing -> check other keys in case more than 2 keys are tied to the same weight
                    else if (!source_is_there && !target_is_there)
                    {
                        bool breaked = false;

                        foreach (var (target_backup, source_backup) in tied_keys.SkipLast(i + 1))
                        {
                            // In case of more than 2 keys tied to the same weight, they are guaranteed to all have
                            // the same source thanks to `get_expanded_tied_weights_keys` so this check is enough

                            if (source_backup == source_param_name)
                            {
                                var target_backup_is_there = !missing_keys.Contains(target_backup);

                                // If the target is present, we found the correct weight to tie into (we know the source is missing)
                                // Note here that we do not tie the missing source right now as well, as it will be done anyway when
                                // the pair (target_backup, source_backup) becomes the main pair (target_param_name, source_param_name)
                                if (target_backup_is_there)
                                {
                                    source_param_name = target_backup;

                                    breaked = true;
                                    break;
                                }
                            }
                        }

                        // If we did not break from the loop, it was impossible to find a source key -> let's raise
                        if (!breaked)
                        {
                            // TODO Cyril: here ideally we want to raise instead of warning, but will break our CI as we have
                            // tests loading model from empty dicts to perform init checks - since we don't raise, add a flag
                            // to NOT remove from missing keys as it's actually still missing
                            remove_from_missing = false;

                            LogHelper.LogWarnning("This checkpoint seem corrupted. The tied weights mapping for this model specifies to tie " +
                                $"{source_param_name} to {target_param_name}, but both are absent from the checkpoint, " +
                                "and we could not find another related tied weight for those keys");
                        }
                    }
                }

                // Perform the actual tying
                source_param = this.get_parameter_or_buffer(source_param_name);

                string name = null;
                object parent = null;

                if (target_param_name.Contains("."))
                {
                    var index = target_param_name.IndexOf(".");

                    var parent_name = target_param_name.Substring(0, index);
                    name = target_param_name.Substring(index + 1);
                    parent = this.get_submodule(parent_name);
                }
                else
                {
                    name = target_param_name;
                    parent = this;
                }

                // Tie the weights
                parent.setattr(name, source_param as object);
                this._adjust_bias(parent, source_param);

                // Remove from missing if necessary
                if (missing_keys is not null && remove_from_missing)
                {
                    missing_keys.Remove(target_param_name);
                }

                i++;
            }
        }

        /// <summary>
        /// Tie the model weights. If `recompute_mapping=False` (default when called internally), it will rely on the
        /// `model.all_tied_weights_keys` attribute, containing the `{target: source}` mapping for the tied params.
        /// If `recompute_mapping=True`, it will re-check all internal submodels and their config to determine the params
        /// that need to be tied. This is the default when `model.tie_weights()` is called on its own, outside of
        /// `__init__`, and `from_pretrained`, in case the config values were changed somewhere.
        /// </summary>
        /// <param name="missing_keys"></param>
        /// <param name="recompute_mapping"></param>
        public virtual async Task tie_weights(HashSet<string> missing_keys = null, bool recompute_mapping = true)
        {
            this._tie_weights(missing_keys, recompute_mapping);
        }

        private void _adjust_bias(dynamic output_embeddings, dynamic input_embeddings)
        {
            if ((output_embeddings as object).getattr<Parameter?>("bias", null) is not null && (output_embeddings as object).hasattr("weight"))
            {
                var weight_shape = output_embeddings.weight.shape;
                output_embeddings.bias.data = nn.functional.pad(output_embeddings.bias.data, new long[] { 0, weight_shape[0] - output_embeddings.bias.shape[0] }, PaddingModes.Constant, 0);
            }

            if ((output_embeddings as object).hasattr("out_features") && (input_embeddings as object).hasattr("num_embeddings"))
            {
                output_embeddings.out_features = input_embeddings.num_embeddings;
            }
        }

        /// <summary>
        /// Check that the `attn_implementation` exists and is supported by the models, and try to get the kernel from hub if
        /// it matches hf kernels pattern. 
        /// </summary>
        /// <param name="attn_implementation"></param>
        /// <param name="is_init_check"></param>
        /// <param name="allow_all_kernels"></param>
        private string _check_and_adjust_attn_implementation(string attn_implementation, bool is_init_check = false, bool allow_all_kernels = false)
        {
            var (is_paged, base_implementation) = generic.split_attention_implementation(attn_implementation);

            // A kernel the model explicitly lists in `_compatible_flash_implementations` is vouched for by
            // the model author, so authorize loading it even when it lives outside the `kernels-community` org.
            if (this._compatible_flash_implementations != null && this._compatible_flash_implementations.Contains(base_implementation))
            {
                allow_all_kernels = true;
            }

            // Auto-correct model's default flash implementation if specified
            if (attn_implementation is not null)
            {
                var compatible_flash_implementations = this._compatible_flash_implementations;

                if (generic.is_flash_attention_requested(requested_attention_implementation: base_implementation)
                                                        && compatible_flash_implementations is not null
                                                        && !compatible_flash_implementations.Contains(base_implementation))
                {
                    var default_flash_implementation = is_paged ? $"paged|{compatible_flash_implementations[0]}" : compatible_flash_implementations[0];

                    LogHelper.LogWarnning($"This model is compatible with the following flash attention implementations: `{compatible_flash_implementations}`. " +
                        $"Automatically falling back to `{default_flash_implementation}` instead of `{attn_implementation}`.");

                    attn_implementation = default_flash_implementation;
                }
            }

            (is_paged, base_implementation) = generic.split_attention_implementation(attn_implementation);

            var applicable_attn_implementation = attn_implementation;

            var requested_original_flash_attn = false;

            if (generic.is_flash_attention_requested(requested_attention_implementation: base_implementation))
            {
                // If FA not installed, do not fail but use kernels instead if possible
                foreach (var fa_version in modeling_flash_attention_utils.FLASH_ATTENTION_COMPATIBILITY_MATRIX.Keys)
                {
                    // Check whether we have an original FA requested but not available in the env
                    if (base_implementation == $"flash_attention_{fa_version}"
                        && !modeling_flash_attention_utils.FLASH_ATTENTION_COMPATIBILITY_MATRIX[fa_version]["general_availability_check"]()) ////to do
                    {
                        requested_original_flash_attn = true;
                        break;
                    }
                }
            }

            if (this._supports_flash_attn && requested_original_flash_attn && import_utils.is_kernels_available() && import_utils.is_torch_npu_available())
            {
                applicable_attn_implementation = modeling_flash_attention_utils.FLASH_ATTN_KERNEL_FALLBACK[base_implementation];

                if (import_utils.is_torch_xpu_available() && base_implementation == "flash_attention_2")
                {
                    // On XPU, kernels library is the native implementation
                    // Disabling this flag to avoid giving wrong fallbacks on errors and warnings
                    requested_original_flash_attn = false;
                }

                if (is_paged)
                {
                    applicable_attn_implementation = $"paged|{applicable_attn_implementation}";
                }
            }

            if (hub_kernels.is_kernel(applicable_attn_implementation))
            {
                try
                {
                    // preload flash attention here to allow compile with fullgraph
                    if (is_paged)
                    {
                        modeling_flash_attention_utils.lazy_import_paged_flash_attention(applicable_attn_implementation, allow_all_kernels: allow_all_kernels);
                    }
                    else
                    {
                        modeling_flash_attention_utils.lazy_import_flash_attention(applicable_attn_implementation, allow_all_kernels: allow_all_kernels);
                    }

                    // log that we used kernel fallback if successful
                    if (requested_original_flash_attn)
                    {
                        LogHelper.LogWarnning($"You do not have `flash_attn` installed, using `{applicable_attn_implementation}` " +
                            "from the `kernels` library instead!");
                    }
                }
                catch (Exception ex)
                {
                    // raise the proper exception for requested flash attention
                    if (requested_original_flash_attn)
                    {
                        var fa_version = int.Parse(base_implementation.LastOrDefault().ToString());  // "flash_attention_(2|3|...)"

                        this._flash_attn_can_dispatch(flash_attn_version: fa_version, is_init_check = is_init_check);
                    }

                    throw ex;
                }
            }
            else
            {
                applicable_attn_implementation = this.get_correct_attn_implementation(applicable_attn_implementation, is_init_check);

                // preload flash attention here to allow compile with fullgraph
                if (generic.is_flash_attention_requested(requested_attention_implementation: applicable_attn_implementation))
                {
                    modeling_flash_attention_utils.lazy_import_flash_attention(applicable_attn_implementation);
                }
            }

            return applicable_attn_implementation;
        }

        public string get_correct_attn_implementation(string requested_attention, bool is_init_check = false)
        {
            var applicable_attention = requested_attention is null ? "sdpa" : requested_attention;

            if (!Enumerable.Concat(["eager"], utils.modeling_utils.ALL_ATTENTION_FUNCTIONS.valid_keys()).Contains(applicable_attention))
            {
                var message = $@"Specified `attn_implementation=""{applicable_attention}""` is not supported. The only possible arguments are " +
                    @"`attn_implementation=""eager""`, `""paged|eager""`";

                // check `supports_flash_attn_2` for BC with custom code. TODO: remove after a few releases
                if (this._supports_flash_attn || this._supports_flash_attn_2)
                {
                    message += ", ";

                    foreach (var fa_version in modeling_flash_attention_utils.FLASH_ATTENTION_COMPATIBILITY_MATRIX.Keys)
                    {
                        message += $@"`""attn_implementation=flash_attention_{fa_version}""`, `""attn_implementation=paged|flash_attention_{fa_version}""`, ";
                    }

                    message = message.SkipLast(2).ToString(); // remove trailing comma
                }

                if (this._supports_sdpa)
                {
                    message += @", `""attn_implementation=sdpa""`, `""attn_implementation=paged|sdpa""`";
                }

                if (this._supports_flex_attn)
                {
                    message += @", `""attn_implementation=flex_attention""`";
                }

                throw new ValueError(message + ".");
            }

            Match fa_matched = Regex.Match(applicable_attention, @"^flash_attention_(\d)$");

            // Perform relevant checks
            if (generic.is_flash_attention_requested(requested_attention_implementation: applicable_attention) && fa_matched.Success)
            {
                var fa_version = int.Parse(fa_matched.Groups[2].Value);  // last digit

                this._flash_attn_can_dispatch(flash_attn_version: fa_version, is_init_check: is_init_check);
            }
            else if (applicable_attention.Contains("flex_attention"))
            {
                this._flex_attn_can_dispatch(is_init_check);
            }
            else if (applicable_attention.Contains("sdpa"))
            {
                // Sdpa is the default, so we try it and fallback to eager otherwise when not possible
                try
                {
                    this._sdpa_can_dispatch(is_init_check);
                }
                catch (Exception ex)
                {
                    if (requested_attention is not null && requested_attention.Contains("sdpa"))
                    {
                        throw ex;
                    }

                    applicable_attention = "eager";
                }
            }

            return applicable_attention;
        }

        /// <summary>
        /// Check the availability of SDPA for a given model.
        /// </summary>
        /// <param name="is_init_check"></param>
        /// <returns></returns>
        private bool _sdpa_can_dispatch(bool is_init_check = false)
        {
            if (!this._supports_sdpa)
            {
                throw new ValueError($"{this.GetType().Name} does not support an attention implementation through torch.nn.functional.scaled_dot_product_attention yet." +
                    " Please request the support for this architecture: https://github.com/huggingface/transformers/issues/28005. If you believe" +
                    @" this error is a bug, please open an issue in Transformers GitHub repository and load your model with the argument `attn_implementation=""eager""` meanwhile. Example: `model = AutoModel.from_pretrained(""openai/whisper-tiny"", attn_implementation=""eager"")`");
            }

            return true;
        }

        /// <summary>
        /// Check the availability of Flex Attention for a given model.
        /// </summary>
        /// <param name="is_init_check"></param>
        /// <returns></returns>
        private bool _flex_attn_can_dispatch(bool is_init_check = false)
        {
            if (!this._supports_flex_attn)
            {
                throw new ValueError($"{this.GetType().Name} does not support an attention implementation through torch's flex_attention." +
                    " Please request the support for this architecture: https://github.com/huggingface/transformers/issues/34809." +
                    " If you believe this error is a bug, please open an issue in Transformers GitHub repository" +
                    " and load your model with the argument `attn_implementation=\"eager\"` meanwhile." +
                    " Example: `model = AutoModel.from_pretrained(\"openai/whisper-tiny\", attn_implementation=\"eager\")`");
            }

            if (!_supports_flex_attn)
            {
                throw new ValueError($"{this.GetType().Name} does not support an attention implementation through torch's flex_attention." +
                    " Please request the support for this architecture: https://github.com/huggingface/transformers/issues/34809." +
                    " If you believe this error is a bug, please open an issue in Transformers GitHub repository" +
                    " and load your model with the argument `attn_implementation=\"eager\"` meanwhile." +
                    " Example: `model = AutoModel.from_pretrained(\"openai/whisper-tiny\", attn_implementation=\"eager\")`");
            }

            return true;
        }

        /// <summary>
        /// Check the availability of Flash Attention for a given model.
        /// </summary>
        /// <param name="flash_attn_version"></param>
        /// <param name="is_init_check"></param>
        /// <returns></returns>
        private bool _flash_attn_can_dispatch(int flash_attn_version, bool is_init_check = false)
        {
            return false; ////to do
        }

        /// <summary>
        /// Check that the `experts_implementation` exists and is supported by the models.
        /// </summary>
        /// <param name="experts_implementation"></param>
        /// <returns></returns>
        private string _check_and_adjust_experts_implementation(string experts_implementation)
        {
            var applicable_experts_implementation = this.get_correct_experts_implementation(experts_implementation);

            return applicable_experts_implementation;
        }

        public string get_correct_experts_implementation(string requested_experts)
        {
            var applicable_experts = requested_experts is null ? "grouped_mm" : requested_experts;
            var base_experts_fns = Enumerable.Concat(["eager"], Enumerable.Concat(moe.ALL_EXPERTS_FUNCTIONS.keys(), finegrained_fp8.ALL_FP8_EXPERTS_FUNCTIONS.keys()).ToList()).ToHashSet().ToList();
            var valid_experts_str_list = base_experts_fns.Select(fn => $@"`experts_implementation=""{fn}""`").ToList();
            valid_experts_str_list[valid_experts_str_list.Count - 1] = "and " + valid_experts_str_list.LastOrDefault();
            var valid_experts_str = string.Join(", ", valid_experts_str_list);

            if (!base_experts_fns.Contains(applicable_experts))
            {
                var message = $@"Specified `experts_implementation=""{applicable_experts}""` is not supported. The only possible arguments are " +
                    "{valid_experts_str}.";

                throw new ValueError(message);
            }

            // Perform relevant checks
            if (applicable_experts == "grouped_mm")
            {
                try
                {
                    this._grouped_mm_can_dispatch();
                }
                catch (Exception ex)
                {
                    if (requested_experts == "grouped_mm")
                    {
                        throw ex;
                    }

                    applicable_experts = "eager";
                }
            }

            return applicable_experts;
        }

        /// <summary>
        /// Check the availability of Grouped MM for a given model.
        /// </summary>
        private bool _grouped_mm_can_dispatch()
        {
            if (!this._can_set_experts_implementation())
            {
                throw new ValueError($"{this.GetType().Name} does not support setting experts implementation.");
            }

            // If no error raised by this point, we can return `True`
            return true;
        }

        private bool _can_set_experts_implementation()
        {
            // Early return if there is a cached value
            var cached_value = this._can_set_experts_implementation_cached_value;

            if (cached_value is bool)
            {
                return cached_value;
            }

            return false; ///to do
        }

        public nn.Module get_submodule(string target)
        {
            foreach (var (name, module) in this.named_modules())
            {
                if (name == target)
                {
                    return module;
                }
            }

            return null;
        }

        /// <summary>
        /// Perform all post processing operations after having loaded some checkpoints into a model, such as moving
        /// missing keys from meta device to their expected device, reinitializing missing weights according to proper
        /// distributions, tying the weights and logging the loading report.
        /// </summary>
        /// <param name="model"></param>
        /// <param name="load_config"></param>
        /// <param name="loading_info"></param>
        /// <returns></returns>
        public async Task<LoadStateDictInfo> finalize_model_loading(PreTrainedModel model, LoadStateDictConfig load_config, LoadStateDictInfo loading_info)
        {
            try
            {
                // Marks tied weights as `_is_hf_initialized` to avoid initializing them (it's very important for efficiency)
                model.mark_tied_weights_as_initialized(loading_info);

                // Move missing (and potentially mismatched) keys and non-persistent buffers back to their expected device from
                // meta device (because they were not moved when loading the weights as they were not in the loaded state dict)
                model._move_missing_keys_from_meta_to_device(loading_info.missing_and_mismatched(),
                                                            load_config.device_map,
                                                            load_config.device_mesh,
                                                            load_config.hf_quantizer);
                // Correctly initialize the missing (and potentially mismatched) keys (all parameters without the `_is_hf_initialized` flag)
                model._initialize_missing_keys(load_config.is_quantized);

                // Tie the weights
                await model.tie_weights(missing_keys: loading_info.missing_keys, recompute_mapping: false);

                // Adjust missing and unexpected keys
                model._adjust_missing_and_unexpected_keys(loading_info);
            }
            finally
            {
                if (model?.config?.ShowStateDictReport == true)
                {
                    loading_report.log_state_dict_report(
                           model: model,
                           pretrained_model_name_or_path: load_config.pretrained_model_name_or_path,
                           ignore_mismatched_sizes: load_config.ignore_mismatched_sizes,
                           loading_info: loading_info
                       );
                }
            }

            return loading_info;
        }

        /// <summary>
        /// Initialize the missing keys (keys that are part of the model parameters, but were NOT found in the loaded state dicts), according to
        /// `_initialize_weights`. Indeed, since the corresponding weights are missing from the state dict, they will not be replaced and need to
        /// be initialized correctly (i.e. weight initialization distribution).
        /// 
        /// Also marks non-missing params/buffers with `_is_hf_initialized` and propagates this flag to modules,
        /// so that `_initialize_weights` can skip fully-initialized modules entirely.
        /// </summary>
        /// <param name="is_quantized"></param>
        private void _initialize_missing_keys(bool is_quantized)
        {
            if (fsdp.is_fsdp_enabled() && !distributed.Utils.is_local_dist_rank_0())
            {
                // Handle FSDP edge case when using cpu ram efficient loading to ensure it is marked as initialized
                // since it will get its weights broadcasted from rank0
                // We actually need to do that only because we want to re-initialize non-persistent buffers with correct values.
                // Everything else in the state_dict will be gathered from rank0, so we don't need re-initialization.
                // We could simply early return after buffer inits if we had a way to init only the non-persistent buffers
                foreach (var key in this.state_dict().Keys)
                {
                    try
                    {
                        var param_or_buffer = this.get_parameter_or_buffer(key);

                        param_or_buffer.is_hf_initialized = true;
                    }
                    catch (Exception ex)
                    {
                    }
                }

                this.is_hf_initialized = true;
            }

            // This will only initialize submodules that are not marked as initialized by the line above.
            if (deepspeed.is_deepspeed_zero3_enabled() && !is_quantized)
            {
                ////to do
            }
            else
            {
                this.initialize_weights();
            }
        }

        /// <summary>
        /// Adjust the `missing_keys` and `unexpected_keys` based on current model's exception rules, to avoid
        /// raising unneeded warnings/errors. This is performed in-place.
        /// </summary>
        /// <param name="loading_info"></param>
        private void _adjust_missing_and_unexpected_keys(LoadStateDictInfo loading_info)
        {
            // Old checkpoints may have keys for rotary_emb.inv_freq for each layer, however we moved this buffer to the main model
            // (so the buffer name has changed). Remove them in such a case. This is another exception that was not added to
            // `_keys_to_ignore_on_load_unexpected` as it touches many models -> we add it manually to the existing patterns
            var has_inv_freq_buffers = this.named_buffers().Any(item => item.name.EndsWith("rotary_emb.inv_freq"));
            var additional_unexpected_patterns = has_inv_freq_buffers ? new HashSet<string> { @"rotary_emb\.inv_freq" } : new HashSet<string>();

            // Same idea for `position_ids`: used to be a persistent buffer, now `persistent=False` in most models.
            var has_position_ids_buffers = this.named_buffers().Any(item => item.name.EndsWith("position_ids"));

            if (has_position_ids_buffers)
            {
                additional_unexpected_patterns.Add(@"(^|\.)position_ids$");
            }

            var missing_patterns = this._keys_to_ignore_on_load_missing ?? new HashSet<string>();
            var unexpected_patterns = (this._keys_to_ignore_on_load_unexpected ?? new HashSet<string>()).Union(additional_unexpected_patterns);
            string ignore_missing_regex = null;
            string ignore_unexpected_regex = null;

            if (missing_patterns.Count > 0)
            {
                ignore_missing_regex = string.Join("|", missing_patterns.Select(pattern => $@"({pattern})"));
            }

            if (unexpected_patterns.Count() > 0)
            {
                ignore_unexpected_regex = string.Join("|", unexpected_patterns.Select(pattern => $@"({pattern})"));
            }

            // Clean-up missing keys
            if (ignore_missing_regex is not null)
            {
                loading_info.missing_keys = loading_info.missing_keys.Where(key => Regex.IsMatch(key, ignore_missing_regex)).ToHashSet();
            }

            // Clean-up unexpected keys
            if (ignore_unexpected_regex is not null)
            {
                loading_info.unexpected_keys = loading_info.unexpected_keys.Where(key => Regex.IsMatch(key, ignore_unexpected_regex)).ToHashSet();
            }
        }

        /// <summary>
        /// Move missing params/buffers off meta to their target device.
        /// </summary>
        /// <param name="missing_keys"></param>
        /// <param name="device_map"></param>
        /// <param name="device_mesh"></param>
        /// <param name="hf_quantizer"></param>
        private void _move_missing_keys_from_meta_to_device(List<string> missing_keys, Dictionary<string, dynamic> device_map, string device_mesh, HfQuantizer hf_quantizer)
        {
            var is_quantized = hf_quantizer is not null;

            // This is the only case where we do not initialize the model on meta device, so we don't have to do anything here
            if (deepspeed.is_deepspeed_zero3_enabled() && !is_quantized)
            {
                return;
            }

            // In this case we need to move everything back
            if (fsdp.is_fsdp_enabled() && !distributed.Utils.is_local_dist_rank_0() && !is_quantized)
            {
                foreach (var (key, param) in this.named_parameters())
                {
                    var value = torch.zeros_like(param, device: "cpu");

                    _load_parameter_into_model(this, key, value);
                }

                foreach (var (key, buffer) in this.named_buffers())
                {
                    var value = torch.zeros_like(buffer, device: "cpu");

                    _load_parameter_into_model(this, key, value);
                }

                return;
            }

            // The tied weight keys are in the "missing" usually, but they should not be moved (they will be tied anyway)
            // This is especially important because if they are moved, they will lose the `_is_hf_initialized` flag, and they
            // will be re-initialized for nothing (which can be quite long)
            if (missing_keys != null)
            {
                foreach (var key in missing_keys.Except(this.all_tied_weights_keys?.Keys?.ToList() ?? new List<string>()))
                {
                    var param = this.get_parameter_or_buffer(key);
                    var param_device = accerate.get_device(device_map, key, valid_torch_device: true);
                    var value = param is not null ? torch.empty_like(param, device: param_device) : null;

                    // For TP, we may need to shard the param
                    if (distributed.Utils.is_dtensor(param)) ////to do
                    {
                        //var local = torch.empty(param._local_tensor.shape, dtype: param.dtype, device: param_device);
                        //value = torch.nn.Parameter(_dtensor_from_local_like(local, param), requires_grad: param.requires_grad);
                    }

                    _load_parameter_into_model(this, key, value);
                }
            }

            // We need to move back non-persistent buffers as well, as they are not part of loaded weights anyway
            foreach (var (key, buffer) in this.named_non_persistent_buffers())
            {
                var buffer_device = accerate.get_device(device_map, key, valid_torch_device: true);
                var value = torch.empty_like(buffer, device: buffer_device);

                _load_parameter_into_model(this, key, value);
            }
        }

        /// <summary>
        /// Similar to `named_buffers`, but only yield non-persistent ones. It is handy as it's not perfectly straightforward
        /// to know if they are persistent or not
        /// </summary>
        /// <param name="recurse"></param>
        /// <param name="remove_duplicate"></param>
        /// <returns></returns>
        public IEnumerable<(string key, Tensor buffer)> named_non_persistent_buffers(bool recurse = true, bool remove_duplicate = true)
        {
            foreach (var (name, tensor) in this.named_buffers(recurse: recurse, include_nonpersistent: !remove_duplicate))
            {
                // We have to grab the parent here, as the attribute `_non_persistent_buffers_set` is on the immediate
                // parent only
                string parent = null;
                string buf_name = null;

                if (name.Contains("."))
                {
                    int index = name.LastIndexOf(".");

                    parent = name.Substring(0, index);
                    buf_name = name.Substring(index + 1);
                }
                else
                {
                    parent = "";
                    buf_name = name;
                }

                var p = this.get_submodule(parent);

                //if (p._non_persistent_buffers_set.Contains(buf_name)) ////to do
                //{
                //    yield return (name, tensor);
                //}
                yield return (name, null);
            }
        }

        /// <summary>
        /// Cast a single parameter or buffer `param_name` into the `model`, with value `tensor`.
        /// </summary>
        /// <param name="model"></param>
        /// <param name="param_name"></param>
        /// <param name="tensor"></param>
        private void _load_parameter_into_model(PreTrainedModel model, string param_name, Tensor tensor)
        {
            var (parent, param_type) = quantizers_utils.get_module_from_name(model, param_name);

            if (parent == null)
            {
                return;
            }

            if (parent.named_parameters().Any(item => item.name == param_type) && !(tensor is TorchSharp.Modules.Parameter))
            {
                tensor = nn.Parameter(tensor, requires_grad: tensor.is_floating_point());
            }

            // We need to use setattr here, as we set non-persistent buffers as well with this function (`load_state_dict`
            // does not allow to do it)
            parent.setattr(param_type, tensor);
        }

        /// <summary>
        /// Adds the `_is_hf_initialized` flag on parameters that will be tied, in order to avoid initializing them
        /// later as they will be tied (overwritten) anyway.
        /// This is very important as most embeddings are tied, and they are huge params (vocabularies are often 256k), so
        /// running inits on them is very costly.
        /// </summary>
        /// <param name="loading_info"></param>
        public void mark_tied_weights_as_initialized(LoadStateDictInfo loading_info)
        {
            if (this.all_tied_weights_keys != null)
            {
                foreach (var tied_param in this.all_tied_weights_keys.Keys)
                {
                    var param = this.get_parameter(tied_param);

                    param.is_hf_initialized = true;
                }
            }

            // Some custom code models define module tying (not parameter tying) in their __init__. When modules themselves are shared,
            // weights inside both modules appear in the `state_dict` but only one will appear in the safetensors checkpoints
            // as they are inherently tied because the 2 modules are the same object. In this case, once we load a parameter
            // inside one of the 2 modules, the other will also automatically be loaded and will have the `_is_hf_initialized`
            // flag (because we call `setattr` with the loaded param on the module, which is the same object), but its counterpart
            // will still appear as a missing key as we never get it out of the set (because it appears in the state_dict as well).
            // So we remove it now - otherwise it's considered missing and will be wrongly reinitialized
            // Note: this is never an issue in main Transformers, as we never do module-tying, only parameter-tying, and we know
            // which params are supposed to be tied to which other params
            if (this.is_custom_code())
            {
                // Remove those that are already initialized, but appear as missing due to module tying (only if they are not known
                // tied weights, i.e. we did not explicitly mark them as initialized just above)
                loading_info.missing_keys = loading_info.missing_keys.Where(key => this.all_tied_weights_keys.ContainsKey(key)
                || !this.get_parameter_or_buffer(key).is_hf_initialized).ToHashSet();
            }
        }

        public Tensor get_parameter_or_buffer(string target)
        {
            try
            {
                return this.get_parameter(target);
            }
            catch (Exception ex)
            {
            }

            try
            {
                return this.get_buffer(target);
            }
            catch (Exception ex)
            {
            }

            var (module, param_name) = quantizers_utils.get_module_from_name(this, target);

            if (param_name == "_extra_state") ////to do
            {

            }

            throw new AttributeError($"`{target}` is neither a parameter, buffer, nor extra state.");
        }

        /// <summary>
        /// Return whether the current model is custom code, i.e. either code loaded from the hub, or defined in any user-specific
        /// module/session.
        /// </summary>
        /// <returns></returns>
        public bool is_custom_code()
        {
            return this.is_remote_code() || !this.GetType().FullName.StartsWith(Initor.ROOT_NAMESPACE);
        }

        /// <summary>
        /// Set whether or not to use the `kernels` library to kernelize some layers of the model.
        /// </summary>
        /// <param name="use_kernels"></param>
        /// <param name="kernel_config"></param>
        /// <param name="mode"></param>
        public void set_use_kernels(bool use_kernels, KernelConfig kernel_config, string mode = null)
        {
            ////to do
        }

        /// <summary>
        /// Returns whether this model can generate sequences with `.generate()`, from the `GenerationMixin`
        /// or one with a similar interface.
        /// </summary>
        /// <param name="cls"></param>
        /// <returns></returns>
        public bool can_generate(Type cls)
        {
            return true; ////to do
        }

        public override void eval()
        {
            this.train(false);
        }

        public override void train(bool mode = true)
        {
            var changed_mode = this.training != mode;
            base.train(mode);

            // Avoid recasting kernels if not necessary
            if (this.use_kernels && changed_mode)
            {
                this.use_kernels = true;
            }
        }

        /// <summary>
        /// Returns whether this model can generate sequences with `.generate()`, from the `GenerationMixin`
        /// or one with a similar interface.
        /// </summary>
        /// <returns></returns>
        public bool can_generate()
        {
            // Directly inherits `GenerationMixin` (or a class ending in the same substring) -> can generate
            var parentTypes = TypeHelper.GetAllParentTypes(this.GetType());
            var parentTypeNames = parentTypes.Select(item => item.Name);
            var hasGenerationMixin = ObjectHelper.GetProperties(this).Any(item => item.PropertyType == typeof(GenerationMixin)
                 || item.PropertyType.IsSubclassOf(typeof(GenerationMixin)));

            if (parentTypeNames.Contains("GenerationMixin") || hasGenerationMixin)
            {
                return true;
            }

            // The class inherits from a class that can generate (recursive check) -> can generate
            foreach (var @base in parentTypes)
            {
                if (@base.hasattr("can_generate"))
                {
                    continue;
                }

                if (!@base.Name.Contains("PreTrainedModel"))
                {
                    var intstance = @base.GetConstructors().FirstOrDefault(item => item.GetParameters().Count() == 0) != null ? Activator.CreateInstance(@base) : null;

                    if (intstance is not null && (intstance as PreTrainedModel)?.can_generate() == true)
                    {
                        return true;
                    }
                }
            }

            // Detects whether `prepare_inputs_for_generation` has been overwritten in the model. Prior to v4.45, this
            // was how we detected whether a model could generate.
            if (this.hasattr("prepare_inputs_for_generation"))
            {
                LogHelper.LogWarnning(
                   $"{this.GetName()} has generative capabilities, as `prepare_inputs_for_generation` is explicitly " +
                   "defined. However, it doesn't directly inherit from `GenerationMixin`. From 👉v4.50👈 onwards, " +
                   "`PreTrainedModel` will NOT inherit from `GenerationMixin`, and this model will lose the ability " +
                   "to call `generate` and other related functions." +
                   "\n  - If you're using `trust_remote_code=True`, you can get rid of this warning by loading the " +
                   "model with an auto class. See https://huggingface.co/docs/transformers/en/model_doc/auto#auto-classes" +
                   "\n  - If you are the owner of the model architecture code, please modify your model class such that " +
                   "it inherits from `GenerationMixin` (after `PreTrainedModel`, otherwise you'll get an exception)." +
                   "\n  - If you are not the owner of the model architecture class, please contact the model code owner " +
                   "to update it."
               );
            }

            // Otherwise, can't generate
            return false;
        }

        /// <summary>
        /// Return a `torch.compile`'d version of `this.__call__`. This is useful to dynamically choose between
        /// non-compiled/compiled `forward` during inference, especially to switch between prefill (where we don't
        /// want to use compiled version to avoid recomputing the graph with new shapes) and iterative decoding
        /// (where we want the speed-ups of compiled version with static shapes).
        /// </summary>
        /// <param name="compile_config"></param>
        /// <returns></returns>
        public Delegate get_compiled_call(CompileConfig compile_config)
        {
            // Only reset it if not present or different from previous config
            if (this.config.model_type.Contains("llama4")) // TODO try to enable for FULL COMPILE HYBRID CACHE SUPPORT
            {
                var methodInfo = MethodHelper.GetMethod(this.GetType(), "call");

                if (methodInfo is not null)
                {
                    return MethodHelper.ConvertToDelegate(methodInfo, this);
                }
            }

            compile_config = compile_config ?? this._default_compile_config();
            CompileConfig default_config = this.generationMixin.generation_config.getattr<dynamic>("compile_config", null) ?? this._default_compile_config();

            var _compiled_call_fn = MethodHelper.GetMethod(this.GetType(), "_compiled_call");

            if (_compiled_call_fn is null || this.getattr<CompileConfig>("_last_compile_config", default_config) != compile_config)
            {
                this._last_compile_config = compile_config;
                //this._compiled_call = torch.compile(this.__call__, **compile_config.to_dict()); ////to do
            }

            return null; // this._compiled_call; ////to do
        }

        /// <summary>
        /// Build the default `CompileConfig` for `get_compiled_call
        /// </summary>
        /// <returns></returns>
        private CompileConfig _default_compile_config()
        {
            if (this.device.type.ToString() == "tpu")
            {
                return new CompileConfig() { backend = "tpu", dynamic = false, mode = "default" };
            }

            return new CompileConfig();
        }

        /// <summary>
        /// Best-effort lookup of the *encoder* module. If provided with `modality` argument,
        /// it looks for a modality-specific encoder in multimodal models(e.g. "image_encoder")
        /// By default the function returns model's text encoder if any, and otherwise returns `this`.

        /// Possible `modality` values are "image", "video" and "audio".
        /// </summary>
        /// <param name="modality"></param>
        /// <returns></returns>
        public dynamic get_encoder(string modality = null)
        {
            string[] possible_module_names = null;

            // NOTE: new models need to use existing names for layers if possible, so this list doesn't grow infinitely
            if (ArrayHelper.GetArray("image", "video").Contains(modality))
            {
                possible_module_names = ["vision_tower", "visual", "vision_model", "vision_encoder", "image_tower"];
            }
            else if (modality == "audio")
            {
                possible_module_names = ["audio_tower", "audio_encoder", "speech_encoder"];
            }
            else if (modality is null)
            {
                possible_module_names = ["text_encoder", "encoder"];
            }
            else
            {
                throw new ValueError($@"Unnrecognized modality, has to be ""image"", ""video"" or ""audio"" but found {modality}");
            }

            foreach (var name in possible_module_names)
            {
                if (this.hasattr(name))
                {
                    return this.getattr<dynamic>(name);
                }
            }

            if (this.base_model != this && MethodHelper.GetMethod(this.base_model.GetType(), "get_encoder") != null)
            {
                var base_encoder = this.base_model.get_encoder(modality: modality);

                // Base model will always have attr `get_encoder` if inherited from `PreTrainedModel`
                // But it doesn't mean that the model has an encoder module, and we need to return `this`
                if (base_encoder.GetType() != this.base_model.GetType())
                {
                    return base_encoder;
                }
            }

            // If this is a base transformer model (no encoder/model attributes), return this
            return this;
        }

        public override ModelOutput forward(ModelForwardInfo input)
        {
            throw new NotImplementedException();
        }
    }
}
