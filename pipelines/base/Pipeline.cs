using SharpUtility.Extension;
using SharpUtility.Helper;
using TorchSharp;
using TransformersSharp.configuration_utils;
using TransformersSharp.Extension;
using TransformersSharp.feature_extraction_utils;
using TransformersSharp.generation.configuration_utils;
using TransformersSharp.image_processing_utils;
using TransformersSharp.modeling_outputs;
using TransformersSharp.modeling_utils;
using TransformersSharp.models.auto;
using TransformersSharp.pipelines.pt_utils;
using TransformersSharp.processing_utils;
using TransformersSharp.tokenization_utils;
using TransformersSharp.torch_utils.data;
using TransformersSharp.typing;
using TransformersSharp.utils;
using TransformersSharp.video_processing_utils;
using static TorchSharp.torch;
using NotImplementedError = PyException.common.NotImplementedError;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.pipelines.@base
{
    /// <summary>
    /// The Pipeline class is the class from which all pipelines inherit. Refer to this class for methods shared across
    /// different pipelines.
    /// </summary>
    public class Pipeline : PushToHubMixin, IScikitCompat
    {
        #region Fields & Properties
        // These flags should be overridden for downstream pipelines. They indicate which preprocessing classes are
        // used by each pipeline. The possible values are:
        // - True (the class is mandatory, raise an error if it's not present in the repo)
        // - None (the class is optional; it should be loaded if present in the repo but the pipeline can work without it)
        // - False (the class is never used by the pipeline and should not be loaded even if present)
        protected virtual bool _load_processor { get; set; }
        protected virtual bool _load_image_processor { get; set; }
        protected virtual bool _load_video_processor { get; set; }
        protected virtual bool _load_feature_extractor { get; set; }
        protected virtual bool _load_tokenizer { get; set; }
        private int? _batch_size = null;
        private int? _num_workers = null;

        // Pipelines that call `generate` have shared logic, e.g. preparing the generation config.
        protected virtual bool _pipeline_calls_generate { get; set; } = false;
        private dynamic default_input_names = null;
        private Dictionary<string, dynamic> _preprocess_params = null;
        private Dictionary<string, dynamic> _forward_params = null;
        private Dictionary<string, dynamic> _postprocess_params = null;

        public string task { get; set; }
        public PreTrainedModel model { get; set; }
        public PreTrainedTokenizerBase tokenizer { get; set; }
        public dynamic feature_extractor { get; set; }
        public BaseImageProcessor image_processor { get; set; }
        public BaseVideoProcessor video_processor { get; set; }
        public ProcessorMixin processor { get; set; }
        public dynamic device { get; set; }
        public bool binary_output { get; set; }
        public PreTrainedModel assistant_model { get; set; }
        public PreTrainedTokenizer assistant_tokenizer { get; set; }
        public string prefix { get; set; }
        public dynamic generation_config { get; set; }
        public int call_count { get; set; }

        public ScalarType? dtype
        {
            get
            {
                return this.model?.dtype;
            }
        }
        #endregion

        public Pipeline(Dictionary<string, dynamic> kwargs = null)
        {

        }

        public Pipeline(PreTrainedModel model, PreTrainedTokenizerBase tokenizer = null, SequenceFeatureExtractor feature_extractor = null,
                        BaseImageProcessor image_processor = null, BaseVideoProcessor video_processor = null, ProcessorMixin processor = null,
                        string task = "", dynamic device = null, bool binary_output = false, Dictionary<string, dynamic> kwargs = null)
        {
            // We need to pop them for _sanitize_parameters call later
            kwargs.pop("args_parser", null);
            kwargs.pop("torch_dtype", null);
            kwargs.pop("dtype", null);

            this.task = task;
            this.model = model;
            this.tokenizer = tokenizer;
            this.feature_extractor = feature_extractor;
            this.image_processor = image_processor;
            this.video_processor = video_processor;
            this.processor = processor;

            // `accelerate` device map
            var hf_device_map = this.model.hf_device_map;

            if (hf_device_map is not null && device is not null)
            {
                throw new ValueError("The model has been loaded with `accelerate` and therefore cannot be moved to a specific device. Please " +
                    "discard the `device` argument when creating your pipeline object.");
            }

            if (device is null)
            {
                if (hf_device_map is not null)
                {
                    // Take the first device used by `accelerate`.
                    device = this.model.hf_device_map.Values.FirstOrDefault();
                }
                else
                {
                    device = 0;
                }
            }

            if (device == -1 && this.model.device is not null)
            {
                device = this.model.device;
            }

            if (device is torch.Device d)
            {
                string name = d.type.ToString().ToLower();

                if ((name == "xpu" && !import_utils.is_torch_xpu_available(check_device: true)) || (name == "hpu" && !import_utils.is_torch_hpu_available()))
                {
                    throw new ValueError($@"{device} is not available, you should use device=""cpu"" instead");
                }

                this.device = d;
            }
            else if (device is string str)
            {
                if ((str.Contains("xpu") && !import_utils.is_torch_xpu_available(check_device: true)) ||
                    (str.Contains("hpu") && !import_utils.is_torch_hpu_available()))
                {
                    throw new ValueError($@"{device} is not available, you should use device=""cpu"" instead");
                }

                this.device = torch.device(str);
            }
            else if ((device is int && device < 0))
            {
                this.device = torch.device("cpu");
            }
            else if (import_utils.is_torch_mlu_available())
            {
                this.device = torch.device($"mlu:{device}");
            }
            else if (import_utils.is_torch_musa_available())
            {
                this.device = torch.device($"musa:{device}");
            }
            else if (import_utils.is_torch_cuda_available())
            {
                this.device = torch.device($"cuda:{device}");
            }
            else if (import_utils.is_torch_npu_available())
            {
                this.device = torch.device($"npu:{device}");
            }
            else if (import_utils.is_torch_hpu_available())
            {
                this.device = torch.device($"hpu:{device}");
            }
            else if (import_utils.is_torch_xpu_available(check_device: true))
            {
                this.device = torch.device($"xpu:{device}");
            }
            else if (import_utils.is_torch_mps_available())
            {
                this.device = torch.device($"mps:{device}");
            }
            else
            {
                this.device = torch.device("cpu");
            }

            if (distributed.Utils.is_torch_distributed_initialized())
            {
                this.device = this.model.device;
            }

            this.binary_output = binary_output;

            // We shouldn't call `model.to()` for models loaded with accelerate as well as the case that model is already on device
            if (this.model.device != this.device && !(this.device is int && this.device < 0) && hf_device_map is null)
            {
                this.model.to(this.device.ToString() as string);
            }

            // If it's a generation pipeline and the model can generate:
            // 1 - create a local generation config. This is done to avoid side-effects on the model as we apply local
            // tweaks to the generation config.
            // 2 - load the assistant model if it is passed.
            if (this._pipeline_calls_generate && this.model.can_generate())
            {
                var result = load_assistant_model(this.model, kwargs.pop("assistant_model", null), kwargs.pop("assistant_tokenizer", null)).GetAwaiter().GetResult();

                this.assistant_model = result.Item1;
                this.assistant_tokenizer = result.Item2;

                this.prefix = this.model.config.hasattr("prefix") ? this.model.config.getattr<string>("prefix") : null;

                // Priority order: kwargs > user_generation_config > model.generation_config > default_pipeline_generation_config
                var default_pipeline_generation_config = this.getattr<GenerationConfig>("_default_generation_config", null);
                var user_generation_config = kwargs.pop("generation_config", null);

                if (MethodHelper.GetMethod(this.model.generationMixin.GetType(), "_prepare_generation_config") != null)
                {
                    var base_config = user_generation_config ?? ObjectHelper.Clone(this.model.generationMixin.generation_config);

                    if (default_pipeline_generation_config is not null)
                    {
                        base_config.update(kwargs: default_pipeline_generation_config.to_dict(), defaults_only: true, allow_custom_entries: true);
                    }

                    GenerativePreTrainedModel gmodel = new GenerativePreTrainedModel()
                    {
                        config = new PreTrainedConfig(kwargs),
                        model = this.model,
                        generation_config = base_config,
                        device = this.device,
                        dtype = this.dtype,
                        main_input_name = this.model.main_input_name,
                        base_model_prefix = this.model.base_model_prefix,
                        hf_quantizer = this.model.hf_quantizer,
                        hf_device_map = this.model.hf_device_map,
                        //_previous_max_cache_length = this
                    };

                    var configResult = this.model.generationMixin._prepare_generation_config(gmodel, generation_config: base_config, kwargs: kwargs);

                    GenerationConfig prepared_generation_config = configResult.Item1;
                    kwargs = configResult.Item2;

                    this.generation_config = prepared_generation_config;

                    // if the `max_new_tokens` is set to the pipeline default, but `max_length` is set to a non-default
                    // value: let's honor `max_length`. E.g. we want Whisper's default `max_length=448` take precedence
                    // over over the pipeline's length default.
                    if (default_pipeline_generation_config is not null
                        && default_pipeline_generation_config.max_new_tokens is not null  // there's a pipeline default
                        && this.generation_config.max_new_tokens == default_pipeline_generation_config.max_new_tokens
                        && this.generation_config.max_length is not null
                        && this.generation_config.max_length != 20)// global default
                    {
                        this.generation_config.max_new_tokens = null;
                    }
                }
                else
                {
                    // TODO (joao): no PT model should reach this line. However, some audio models with complex
                    // inheritance patterns do. Streamline those models such that this line is no longer needed.
                    // In those models, the default generation config is not (yet) used.
                    this.generation_config = ObjectHelper.Clone(this.model.generationMixin.generation_config);
                }

                // Update the generation config with task specific params if they exist.
                // NOTE: 1. `prefix` is pipeline-specific and doesn't exist in the generation config.
                //       2. `task_specific_params` is a legacy feature and should be removed in a future version.
                Dictionary<string, Dictionary<string, dynamic>> task_specific_params = this.model.config.getattr<Dictionary<string, Dictionary<string, dynamic>>>("task_specific_params", null);

                if (task_specific_params is not null && task_specific_params.ContainsKey(task))
                {
                    Dictionary<string, dynamic> this_task_params = task_specific_params.GetValueOrDefault(task);

                    if (this_task_params.ContainsKey("prefix"))
                    {
                        this.prefix = this_task_params.pop("prefix");
                    }

                    this.generation_config.update(this_task_params);
                }

                // If the tokenizer has a pad token but the model doesn't, set it so that `generate` is aware of it.
                if (this.tokenizer is not null
                    && this.tokenizer.pad_token_id is not null
                    && this.generation_config.pad_token_id is null)
                {
                    this.generation_config.pad_token_id = this.tokenizer.pad_token_id;
                }

                this.call_count = 0;
                this._batch_size = kwargs.pop("batch_size", null);
                this._num_workers = kwargs.pop("num_workers", null);
                (this._preprocess_params, this._forward_params, this._postprocess_params) = this._sanitize_parameters(generate_kwargs: kwargs);

                // In processor only mode, we can get the modality processors from the processor
                if (this.processor is not null && this.tokenizer is null && this.feature_extractor is null && this.image_processor is null)
                {
                    this.tokenizer = this.processor.getattr<PreTrainedTokenizer>("tokenizer", null);
                    this.feature_extractor = this.processor.getattr<SequenceFeatureExtractor>("feature_extractor", null);
                    this.image_processor = this.processor.getattr<BaseImageProcessor>("image_processor", null);
                }

                if (this.image_processor is null && this.feature_extractor is not null)
                {
                    if (this.feature_extractor is BaseImageProcessor bip)
                    {
                        // Backward compatible change, if users called
                        // ImageSegmentationPipeline(.., feature_extractor=MyFeatureExtractor())
                        // then we should keep working
                        this.image_processor = bip;
                    }
                }
            }
        }

        protected virtual (Dictionary<string, dynamic>, Dictionary<string, dynamic>, Dictionary<string, dynamic>) _sanitize_parameters(
             int? chunk_length_s = null, int? stride_length_s = null, bool? ignore_warning = null, Dictionary<string, dynamic> decoder_kwargs = null,
             string return_timestamps = null, bool? return_language = null, Dictionary<string, dynamic> generate_kwargs = null)
        {
            throw new NotFiniteNumberException("_sanitize_parameters not implemented");
        }

        /// <summary>
        /// Prepares the assistant model and the assistant tokenizer for a pipeline whose model that can call `generate`.
        /// </summary>
        /// <param name="model"></param>
        /// <param name="assistant_model"></param>
        /// <param name="assistant_tokenizer"></param>
        /// <returns></returns>
        public async Task<(PreTrainedModel, PreTrainedTokenizerBase)> load_assistant_model(PreTrainedModel model, dynamic assistant_model = null, PreTrainedTokenizer assistant_tokenizer = null)
        {
            if (!model.can_generate() || assistant_model is null)
            {
                return (null, null);
            }

            PreTrainedModel loaded_assistant_model = null;
            PreTrainedTokenizerBase loaded_assistant_tokenizer = null;

            // If the model is passed as a string, load the model and the corresponding tokenizer
            if (assistant_model is string str)
            {
                var result = await AutoConfig.from_pretrained(assistant_model);
                var assistant_config = ObjectHelper.IsTuple(result) ? result.Item1 : result;

                loaded_assistant_model = await @base.Utils.load_model(assistant_model, config: assistant_config);
                loaded_assistant_model = loaded_assistant_model.to<PreTrainedModel>(device: model.device, type: model.dtype.Value);
                loaded_assistant_tokenizer = await AutoTokenizer.from_pretrained(assistant_model);
            }
            else
            {
                loaded_assistant_model = assistant_model;
                loaded_assistant_tokenizer = assistant_tokenizer;
            }

            // Finally, let's check the tokenizers: if the two models have different tokenizers, we need to keep the assistant
            // tokenizer
            var model_text_config = model.config.get_text_config();
            var assistant_text_config = loaded_assistant_model.config.get_text_config();
            var same_vocab_size = model_text_config.vocab_size == assistant_text_config.vocab_size;

            var same_special_tokens = ArrayHelper.GetArray("eos_token_id", "pad_token_id", "bos_token_id").All(token =>
                                model_text_config.getattr<int?>(token) == assistant_text_config.getattr<int?>(token));

            if (same_vocab_size && same_special_tokens)
            {
                loaded_assistant_tokenizer = null;
            }
            else if (loaded_assistant_tokenizer is null)
            {
                throw new ValueError("The assistant model has a different tokenizer than the main model. You should pass the assistant " +
                    "tokenizer.");
            }

            return (loaded_assistant_model, loaded_assistant_tokenizer);
        }

        public void predict(dynamic X)
        {
            throw new NotImplementedException();
        }

        public void transform(dynamic X)
        {
            throw new NotImplementedException();
        }

        protected virtual ModelOutput _forward(ModelOutput model_inputs, dynamic return_timestamps = null, bool? return_language = null, Dictionary<string, dynamic> generate_kwargs = null)
        {
            throw new NotImplementedError("_forward not implemented");
        }

        public ModelOutput foreard(dynamic model_inputs, Dictionary<string, dynamic> forward_params = null)
        {
            ModelOutput model_outputs = null;

            using (torch.no_grad())
            {
                model_outputs = this._forward(model_inputs, generate_kwargs: forward_params);
            }

            return model_outputs;
        }

        public virtual ModelOutput call(dynamic inputs, int? num_workers = null, int? batch_size = null, List<dynamic> args = null, Dictionary<string, dynamic> kwargs = null)
        {
            if (args.HasValue())
            {
                LogHelper.LogWarnning($"Ignoring args : {args.ToFridenlyString()}");
            }

            ////to do

            if (num_workers is null)
            {
                if (this._num_workers is null)
                {
                    num_workers = 0;
                }
                else
                {
                    num_workers = this._num_workers;
                }
            }

            if (batch_size is null)
            {
                if (this._batch_size is null)
                {
                    batch_size = 1;
                }
                else
                {
                    batch_size = this._batch_size;
                }
            }

            var (preprocess_params, forward_params, postprocess_params) = this._sanitize_parameters(generate_kwargs: kwargs.clone());

            // Fuse __init__ params and __call__ params without modifying the __init__ ones.
            preprocess_params.update(this._preprocess_params);
            forward_params.update(this._forward_params);
            postprocess_params.update(this._postprocess_params);

            this.call_count += 1;

            if (this.call_count > 10 && this.device.type == "cuda")
            {
                LogHelper.LogWarnning("You seem to be using the pipelines sequentially on GPU. In order to maximize efficiency please use a" +
                                      " dataset");
            }

            var is_list = ObjectHelper.IsList(inputs);

            if (is_list)////to do
            {
                return null;
            }
            else if (this is ChunkPipeline chunkPipeline)
            {
                var iterator = chunkPipeline.get_iterator(new List<dynamic>() { inputs }, num_workers: num_workers.Value, batch_size: batch_size.Value, preprocess_params: preprocess_params, forward_params: forward_params, postprocess_params: postprocess_params);

                var result = iterator.iter().next();

                return result;
            }
            else
            {
                return this.run_single(inputs, preprocess_params, forward_params, postprocess_params);
            }
        }

        public virtual dynamic run_single(dynamic inputs, Dictionary<string, dynamic> preprocess_params, Dictionary<string, dynamic> forward_params, Dictionary<string, dynamic> postprocess_params)
        {
            var model_inputs = this.preprocess(inputs, preprocess_parameters: preprocess_params.clone());
            var model_outputs = this.forward(model_inputs, forward_params.clone());
            var outputs = this.postprocess(model_outputs, postprocess_params.clone());

            return outputs;
        }

        public virtual IEnumerable<ModelOutput> preprocess(object inputs, float chunk_length_s = 0.0f, object stride_length_s = null, Dictionary<string, dynamic> preprocess_parameters = null)
        {
            throw new NotImplementedError("preprocess not implemented");
        }

        public ModelOutput forward(dynamic model_inputs, Dictionary<string, dynamic> forward_params)
        {
            var model_outputs = this._forward(model_inputs, generate_kwargs: forward_params);

            return model_outputs;
        }

        public virtual dynamic postprocess(dynamic model_outputs, dynamic return_timestamps = null, bool? return_language = null, Dictionary<string, dynamic> decoder_kwargs = null)
        {
            throw new NotImplementedError("postprocess not implemented");
        }

        public virtual PipelineIterator get_iterator(dynamic inputs, int num_workers, int batch_size,
                  Dictionary<string, dynamic> preprocess_params, Dictionary<string, dynamic> forward_params, Dictionary<string, dynamic> postprocess_params)
        {
            Dataset<dynamic> dataset = null;

            if (ObjectHelper.IsList(inputs))
            {
                Delegate process = this.preprocess;

                dataset = new PipelineDataset(inputs, process, preprocess_params);
            }
            else
            {
                if (num_workers > 1)
                {
                    LogHelper.LogWarnning("For iterable dataset using num_workers>1 is likely to result" +
                                          " in errors since everything is iterable, setting `num_workers=1`" +
                                          " to guarantee correctness.");

                    num_workers = 1;
                }

                Delegate preprocess = this.preprocess;

                dataset = new PipelineIterator(inputs, preprocess, kwargs: preprocess_params);
            }

            if (!Environment.GetEnvironmentVariables().Contains("TOKENIZERS_PARALLELISM"))
            {
                LogHelper.LogInfo("Disabling tokenizer parallelism, we're using DataLoader multithreading already");

                Environment.SetEnvironmentVariable("TOKENIZERS_PARALLELISM", "false");
            }

            // TODO hack by collating feature_extractor and image_processor
            feature_extractor = this.feature_extractor is not null ? this.feature_extractor : this.image_processor;
            Delegate no_collate_fn = @base.Utils.no_collate_fn;
            var collate_fn = batch_size == 1 ? no_collate_fn : @base.Utils.pad_collate_fn(this.tokenizer, feature_extractor);

            var dataloader = new torch_utils.data.DataLoader(dataset: dataset, batch_size: batch_size, shuffle: null, collate_fn: collate_fn, num_workers: num_workers);
            var model_iterator = new PipelinePackIterator(dataloader, this.forward, loader_batch_size: batch_size, kwargs: forward_params);
            var final_iterator = new PipelineIterator(model_iterator, this.postprocess, kwargs: postprocess_params);

            return final_iterator;
        }
    }
}
