using HuggingFaceHubSharp;
using HuggingFaceHubSharp.Model;
using Newtonsoft.Json.Linq;
using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;
using System.Reflection;
using TorchSharp;
using TransformersSharp.configuration_utils;
using TransformersSharp.Extension;
using TransformersSharp.feature_extraction_utils;
using TransformersSharp.image_processing_utils;
using TransformersSharp.models.auto;
using TransformersSharp.models.auto.document_question_answering;
using TransformersSharp.models.auto.fill_mask;
using TransformersSharp.models.auto.image_classification;
using TransformersSharp.models.auto.image_feature_extraction;
using TransformersSharp.models.auto.image_processing_auto;
using TransformersSharp.models.auto.image_segmentation;
using TransformersSharp.models.auto.image_text_to_text;
using TransformersSharp.models.auto.keypoint_matching;
using TransformersSharp.models.auto.mask_generation;
using TransformersSharp.models.auto.modeling_auto;
using TransformersSharp.models.auto.object_detection;
using TransformersSharp.models.auto.processing_auto;
using TransformersSharp.models.auto.text_generation;
using TransformersSharp.models.auto.video_classification;
using TransformersSharp.models.auto.video_processing_auto;
using TransformersSharp.models.auto.zero_shot_audio_classification;
using TransformersSharp.models.auto.zero_shot_classification;
using TransformersSharp.models.auto.zero_shot_image_classification;
using TransformersSharp.models.auto.zero_shot_object_detection;
using TransformersSharp.pipelines.any_to_any;
using TransformersSharp.pipelines.audio_classification;
using TransformersSharp.pipelines.automatic_speech_recognition;
using TransformersSharp.pipelines.@base;
using TransformersSharp.pipelines.depth_estimation;
using TransformersSharp.pipelines.feature_extraction;
using TransformersSharp.pipelines.table_question_answering;
using TransformersSharp.pipelines.text_classification;
using TransformersSharp.pipelines.text_to_audio;
using TransformersSharp.pipelines.token_classification;
using TransformersSharp.processing_utils;
using TransformersSharp.tokenization_utils;
using TransformersSharp.utils;

namespace TransformersSharp.pipelines
{
    public class Initor
    {

        #region Fields & Properties
        public static PipelineRegistry PIPELINE_REGISTRY = null;

        public static readonly Dictionary<string, Dictionary<string, dynamic>> SUPPORTED_TASKS = new Dictionary<string, Dictionary<string, dynamic>>()
        {
            { "audio-classification", new Dictionary<string,dynamic>() {
                {"impl", typeof(AudioClassificationPipeline) },
                {"pt",  typeof(AutoModelForAudioClassification) },
                {"default", new Dictionary<string,dynamic>() { { "model", ("superb/wav2vec2-base-superb-ks", "372e048")  } } },
                {"type", "audio"}
            }},
            { "automatic-speech-recognition", new Dictionary<string,dynamic>() {
                {"impl", typeof(AutomaticSpeechRecognitionPipeline) },
                {"pt", new List<Type>{typeof(AutoModelForCTC), typeof(AutoModelForTDT), typeof(AutoModelForSpeechSeq2Seq) }   },
                {"default",new Dictionary<string,dynamic>()  {{ "model", ("facebook/wav2vec2-base-960h", "22aad52") } } },
                {"type", "multimodal"}
            }},
            { "text-to-audio",  new Dictionary<string,dynamic>() {
                {"impl", typeof(TextToAudioPipeline) },
                {"pt", new List<Type>{typeof(AutoModelForTextToWaveform), typeof(AutoModelForTextToSpectrogram) } },
                {"default", new Dictionary<string,dynamic>() {{ "model", ("suno/bark-small", "1dbd7a1")} } },
                {"type", "text" }
            }},
            { "feature-extraction",  new Dictionary<string,dynamic>() {
                {"impl", typeof(FeatureExtractionPipeline) },
                {"pt", typeof(AutoModel) },
                {"default", new Dictionary<string,dynamic>(){{ "model", ("distilbert/distilbert-base-cased", "6ea8117")} } },
                {"type", "text" }
            }},
            { "text-classification",  new Dictionary<string,dynamic>() {
                {"impl", typeof(TextClassificationPipeline) },
                {"pt", typeof(AutoModelForSequenceClassification) },
                {"default", new Dictionary<string,dynamic>(){ { "model", ("distilbert/distilbert-base-uncased-finetuned-sst-2-english", "714eb0f") } } },
                {"type", "text" }
            }},
            { "token-classification",  new Dictionary<string,dynamic>() {
                {"impl", typeof(TokenClassificationPipeline) },
                {"pt", typeof(AutoModelForTokenClassification) },
                {"default",  new Dictionary<string,dynamic>(){ { "model", ("dbmdz/bert-large-cased-finetuned-conll03-english", "4c53496") } } },
                {"type", "text" }
            }},
            { "table-question-answering", new Dictionary<string,dynamic>() {
                {"impl", typeof(TableQuestionAnsweringPipeline) },
                {"pt", typeof(AutoModelForTableQuestionAnswering) },
                {"default",new Dictionary<string,dynamic>(){ { "model", ("google/tapas-base-finetuned-wtq", "e3dde19")} } },
                {"type", "text" }
            }},
            { "document-question-answering", new Dictionary<string,dynamic>() {
                {"impl", typeof(DocumentQuestionAnsweringPipeline) },
                {"pt", typeof(AutoModelForDocumentQuestionAnswering) },
                {"default", new Dictionary<string,dynamic>(){{ "model", ("impira/layoutlm-document-qa", "beed3c4")} } },
                {"type", "multimodal" }
            }},
            { "fill-mask", new Dictionary<string,dynamic>() {
                {"impl", typeof(FillMaskPipeline) },
                {"pt", typeof(AutoModelForMaskedLM) },
                {"default",  new Dictionary<string,dynamic>(){ { "model", ("distilbert/distilroberta-base", "fb53ab8") } } },
                {"type", "text" }
            }},
            { "text-generation", new Dictionary<string,dynamic>() {
                {"impl", typeof(TextGenerationPipeline) },
                {"pt", typeof(AutoModelForCausalLM) },
                {"default",  new Dictionary<string,dynamic>(){ { "model", ("HuggingFaceTB/SmolLM3-3B", "a07cc9a") } } },
                {"type", "text" }
            }},
            { "zero-shot-classification", new Dictionary<string,dynamic>() {
                {"impl", typeof(ZeroShotClassificationPipeline) },
                {"pt", typeof(AutoModelForSequenceClassification) },
                {"default",  new Dictionary<string,dynamic>(){
                    {"model", ("facebook/bart-large-mnli", "d7645e1") },
                    {"config", ("facebook/bart-large-mnli", "d7645e1") }
                } } ,
                {"type", "text" }
            }},
            { "zero-shot-image-classification", new Dictionary<string,dynamic>() {
                {"impl", typeof(ZeroShotImageClassificationPipeline) },
                {"pt", typeof(AutoModelForZeroShotImageClassification) },
                {"default",  new Dictionary<string,dynamic>(){ { "model", ("openai/clip-vit-base-patch32", "3d74acf")} } },
                {"type", "multimodal" }
            }},
            { "zero-shot-audio-classification", new Dictionary<string,dynamic>() {
                {"impl", typeof(ZeroShotAudioClassificationPipeline) },
                {"pt", (typeof(AutoModel)) },
                {"default",  new Dictionary<string,dynamic>(){ { "model", ("laion/clap-htsat-fused", "cca9e28")} } },
                {"type", "multimodal" }
            }},
            { "image-classification", new Dictionary<string,dynamic>() {
                {"impl", typeof(ImageClassificationPipeline) },
                {"pt", typeof(AutoModelForImageClassification) },
                {"default", new Dictionary<string,dynamic>(){ { "model", ("google/vit-base-patch16-224", "3f49326")} } },
                {"type", "image" }
            }},
            { "image-feature-extraction", new Dictionary<string,dynamic>() {
                {"impl", typeof(ImageFeatureExtractionPipeline) },
                {"pt", typeof(AutoModel) },
                {"default", new Dictionary<string,dynamic>(){{ "model", ("google/vit-base-patch16-224", "3f49326")} } },
                {"type", "image" }
            }},
            { "image-segmentation", new Dictionary<string,dynamic>() {
                {"impl", typeof(ImageSegmentationPipeline) },
                {"pt", new Type[]{typeof(AutoModelForImageSegmentation), typeof(AutoModelForSemanticSegmentation) } },
                {"default", new Dictionary<string,dynamic>(){{ "model", ("facebook/detr-resnet-50-panoptic", "d53b52a")} } },
                {"type", "multimodal" }
            }},
            { "image-text-to-text", new Dictionary<string,dynamic>() {
                {"impl", typeof(ImageTextToTextPipeline) },
                {"pt", typeof(AutoModelForImageTextToText) },
                {"default", new Dictionary<string,dynamic>(){{ "model", ("Qwen/Qwen3-VL-2B-Instruct", "8964489")} } },
                {"type", "multimodal" }
            }},
            {"object-detection", new Dictionary<string,dynamic>() {
                {"impl", typeof(ObjectDetectionPipeline) },
                {"pt", typeof(AutoModelForObjectDetection) },
                {"default", new Dictionary<string,dynamic>(){ { "model", ("facebook/detr-resnet-50", "1d5f47b") } } },
                {"type", "multimodal" }
            }},
            { "zero-shot-object-detection", new Dictionary<string,dynamic>() {
                {"impl", typeof(ZeroShotObjectDetectionPipeline) },
                {"pt", typeof(AutoModelForZeroShotObjectDetection) },
                {"default", new Dictionary<string,dynamic>(){ { "model", ("google/owlvit-base-patch32", "cbc355f")} } },
                {"type", "multimodal" }
            }},
            { "depth-estimation", new Dictionary<string,dynamic>() {
                {"impl", typeof(DepthEstimationPipeline) },
                {"pt", typeof(AutoModelForDepthEstimation) },
                {"default",  new Dictionary<string,dynamic>(){{ "model", ("Intel/dpt-large", "bc15f29")} } },
                {"type", "image" }
            }},
            { "video-classification",new Dictionary<string,dynamic>() {
                {"impl", typeof(VideoClassificationPipeline) },
                {"pt", typeof(AutoModelForVideoClassification) },
                {"default", new Dictionary<string,dynamic>(){ { "model", ("MCG-NJU/videomae-base-finetuned-kinetics", "488eb9a") } } },
                {"type", "video" }
            }},
            { "mask-generation",new Dictionary<string,dynamic>() {
                {"impl", typeof(MaskGenerationPipeline) },
                {"pt", typeof(AutoModelForMaskGeneration) },
                {"default", new Dictionary<string,dynamic>(){{ "model", ("facebook/sam-vit-huge", "87aecf0")} } },
                {"type", "multimodal" }
            }},
            { "keypoint-matching",new Dictionary<string,dynamic>() {
                {"impl", typeof(KeypointMatchingPipeline) },
                {"pt", typeof(AutoModelForKeypointMatching) },
                {"default", new Dictionary<string,dynamic>(){{ "model", ("magic-leap-community/superglue_outdoor", "f4041f8")} } },
                {"type", "image" }
            }},
            { "any-to-any",new Dictionary<string,dynamic>() {
                {"impl", typeof(AnyToAnyPipeline) },
                {"tf", new List<dynamic>(){ } },
                {"pt", typeof(AutoModelForMultimodalLM) },
                {"default",new Dictionary<string,dynamic>(){ { "model", new Dictionary<string,dynamic>() {  {"pt", ("google/gemma-3n-E4B-it", "c1221e9") } } } } } ,
                {"type", "multimodal" }
            }}
        };

        // Register all the supported tasks here
        public static readonly Dictionary<string, string> TASK_ALIASES = new Dictionary<string, string>()
        {
            {"sentiment-analysis", "text-classification" },
            {"ner", "token-classification" },
            {"text-to-speech", "text-to-audio" }
        };
        #endregion

        static Initor()
        {
            PIPELINE_REGISTRY = new PipelineRegistry(supported_tasks: SUPPORTED_TASKS, task_aliases: TASK_ALIASES);
        }

        /// <summary>
        /// Utility factory method to build a [`Pipeline`].
        /// </summary>
        /// <param name="task"></param>
        /// <param name="model"></param>
        /// <param name="config"></param>
        /// <param name="tokenizer"></param>
        /// <param name="feature_extractor"></param>
        /// <param name="image_processor"></param>
        /// <param name="video_processor"></param>
        /// <param name="processor"></param>
        /// <param name="revision"></param>
        /// <param name="use_fast"></param>
        /// <param name="token"></param>
        /// <param name="device"></param>
        /// <param name="device_map"></param>
        /// <param name="dtype"></param>
        /// <param name="trust_remote_code"></param>
        /// <param name="model_kwargs"></param>
        /// <param name="pipeline_class"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public static async Task<Pipeline> pipeline(
                string task = null,
                dynamic model = null,
                object config = null,
                dynamic tokenizer = null,
                dynamic feature_extractor = null,
                dynamic image_processor = null,
                dynamic video_processor = null,
                dynamic processor = null,
                string revision = null,
                bool use_fast = true,
                dynamic token = null,
                dynamic device = null,
                dynamic device_map = null,
                dynamic dtype = null,
                bool? trust_remote_code = null,
                Dictionary<string, dynamic> model_kwargs = null,
                Type pipeline_class = null,
                Dictionary<string, dynamic> kwargs = null)
        {
            dtype ??= "auto";

            model_kwargs ??= new Dictionary<string, dynamic>();

            var code_revision = kwargs.pop("code_revision", null);
            var commit_hash = kwargs.pop("_commit_hash", null);
            var local_files_only = kwargs.get("local_files_only", false);

            var hub_kwargs = new Dictionary<string, dynamic>
            {
                {"revision", revision},
                {"token", token },
                {"trust_remote_code", trust_remote_code },
                {"_commit_hash", commit_hash},
                {"local_files_only", local_files_only}
            };

            if (task is null && model is null)
            {
                throw new RuntimeError("Impossible to instantiate a pipeline without either a task or a model " +
                                       "being specified. " +
                                       "Please provide a task class or a model");
            }

            if (model is null && tokenizer is not null)
            {
                throw new RuntimeError("Impossible to instantiate a pipeline with tokenizer specified but not the model as the provided tokenizer" +
                                       " may not be compatible with the default model. Please provide a PreTrainedModel class or a" +
                                       " path/identifier to a pretrained model when providing tokenizer.");
            }

            if (model is null && feature_extractor is not null)
            {
                throw new RuntimeError("Impossible to instantiate a pipeline with feature_extractor specified but not the model as the provided" +
                                       " feature_extractor may not be compatible with the default model. Please provide a PreTrainedModel class" +
                                       " or a path/identifier to a pretrained model when providing feature_extractor.");
            }

            string pretrained_model_name_or_path = null;

            if (commit_hash is null)
            {
                if (config is string)
                {
                    pretrained_model_name_or_path = config as string;
                }
                else if (config is null && model is string)
                {
                    pretrained_model_name_or_path = model;
                }

                string resolved_config_file = null;

                if (!(config is PreTrainedConfig) && pretrained_model_name_or_path is not null)
                {
                    // We make a call to the config file first (which may be absent) to get the commit hash as soon as possible
                    resolved_config_file = await utils.hub.cached_file(pretrained_model_name_or_path,
                                            utils.UtilsInitor.CONFIG_NAME,
                                            _raise_exceptions_for_gated_repo: false,
                                            _raise_exceptions_for_missing_entries: false,
                                            _raise_exceptions_for_connection_errors: false,
                                            cache_dir: model_kwargs.get<string>("cache_dir"),
                                            kwargs: hub_kwargs.clone());

                    hub_kwargs["_commit_hash"] = utils.hub.extract_commit_hash(resolved_config_file, commit_hash);
                }
                else
                {
                    hub_kwargs["_commit_hash"] = config.getattr<string>("_commit_hash", null);
                }
            }

            // Config is the primordial information item.
            // Instantiate config if needed
            string adapter_path = null;

            var args = new Dictionary<string, dynamic>();

            args["_from_pipeline"] = task;
            args["code_revision"] = code_revision;
            args.update(kwargs);
            args.update(hub_kwargs);
            args.update(model_kwargs);

            if (config is string str)
            {
                var result = await AutoConfig.from_pretrained(str, kwargs: args.clone());

                config = ObjectHelper.IsTuple(result) ? result.Item1 : result;

                hub_kwargs["_commit_hash"] = (config as PreTrainedConfig)._commit_hash;
            }
            else if (config is null && model is string str2)
            {
                // Check for an adapter file in the model path if PEFT is available
                if (import_utils.is_peft_available())
                {
                    // `find_adapter_config_file` doesn't accept `trust_remote_code`
                    var _hub_kwargs = hub_kwargs.Where(item => item.Key != "trust_remote_code").ToDictionary();

                    var maybe_adapter_path = await peft_utils.find_adapter_config_file(model,
                                                token: hub_kwargs["token"],
                                                revision: hub_kwargs["revision"],
                                                _commit_hash: hub_kwargs["_commit_hash"]
                                            );

                    if (maybe_adapter_path is not null)
                    {
                        var adapter_config = FileHelper.ReadFileAsJson(maybe_adapter_path);

                        adapter_path = str2;

                        // Only override the model name/path if the current value doesn't point to a
                        // complete model with an embedded adapter so that local models with embedded
                        // adapters will load from the local base model rather than pull the base
                        // model named in the adapter's config from the hub.
                        if (!Path.Exists(str2) || !Path.Exists(Path.Combine(model, UtilsInitor.CONFIG_NAME)))
                        {
                            model = adapter_config["base_model_name_or_path"];
                        }
                    }
                }

                var result = (await AutoConfig.from_pretrained(model, kwargs: args.clone()));

                config = ObjectHelper.IsTuple(result) ? result.Item1 : result;

                hub_kwargs["_commit_hash"] = (config as PreTrainedConfig)._commit_hash;
            }

            var custom_tasks = new Dictionary<string, Dictionary<string, dynamic>>();

            if (config is not null && ((config as PreTrainedConfig).custom_pipelines?.Count ?? 0) > 0)
            {
                custom_tasks = (config as PreTrainedConfig).custom_pipelines;

                if (task is null && trust_remote_code is not false)
                {
                    if (custom_tasks.Count == 1)
                    {
                        task = custom_tasks.Keys.FirstOrDefault();
                    }
                    else
                    {
                        throw new RuntimeError("We can't infer the task automatically for this model as there are multiple tasks available. Pick " +
                            $"one in {custom_tasks.Keys.ToFridenlyString()}");
                    }
                }
            }

            if (task is null && model is not null)
            {
                if (!(model is string))
                {
                    throw new RuntimeError("Inferring the task automatically requires to check the hub with a model_id defined as a `str`. " +
                        $"{model} is not a valid model_id.");
                }

                task = await get_task(model, token);
            }

            string normalized_task = null;
            Dictionary<string, dynamic> targeted_task = null;
            Dictionary<string, string> task_options = null;

            // Retrieve the task
            if (custom_tasks.ContainsKey(task))
            {
                (targeted_task, task_options) = clean_custom_task(custom_tasks[task]);

                if (pipeline_class is null)
                {
                    if (trust_remote_code != true)
                    {
                        throw new ValueError("Loading this pipeline requires you to execute the code in the pipeline file in that" +
                                            " repo on your local machine. Make sure you have read the code there to avoid malicious use, then" +
                                            " set the option `trust_remote_code=True` to remove this error.");
                    }

                    var class_ref = targeted_task["impl"];
                    pipeline_class = dynamic_module_utils.get_class_from_dynamic_module(class_ref, model, code_revision: code_revision, kwargs: hub_kwargs);
                }
            }
            else
            {
                (normalized_task, targeted_task, task_options) = check_task(task);

                if (pipeline_class is null)
                {
                    pipeline_class = targeted_task["impl"];
                }
            }

            // Use default model/config/tokenizer for the task if no model is provided
            if (model is null)
            {
                string default_revision = null;

                (model, default_revision) = @base.Utils.get_default_model_and_revision(targeted_task, task_options);

                revision = revision is not null ? revision : default_revision;

                LogHelper.LogWarnning($"No model was supplied, defaulted to {model} and revision {revision}.\n" +
                    "Using a pipeline without specifying a model name and revision in production is not recommended.");

                hub_kwargs["revision"] = revision;

                if (config is null && (model is string))
                {
                    var result = await AutoConfig.from_pretrained(model, kwargs: args.clone());

                    config = ObjectHelper.IsTuple(result) ? result.Item1 : result;

                    hub_kwargs["_commit_hash"] = (config as PreTrainedConfig)._commit_hash;
                }
            }

            if (device_map is not null)
            {
                if (model_kwargs.ContainsKey("device_map"))
                {
                    throw new ValueError(@"You cannot use both `pipeline(... device_map=..., model_kwargs={""device_map"":...})` as those" +
                        " arguments might conflict, use only one.)");
                }

                if (device is not null)
                {
                    LogHelper.LogWarnning("Both `device` and `device_map` are specified. `device` will override `device_map`. You" +
                        " will most likely encounter unexpected behavior. Please remove `device` and keep `device_map`.");
                }

                model_kwargs["device_map"] = device_map;
            }

            // BC for the `torch_dtype` argument
            var torch_dtype = kwargs.get<string>("torch_dtype");

            if (torch_dtype is not null)
            {
                LogHelper.LogWarnning("`torch_dtype` is deprecated! Use `dtype` instead!");

                // If both are provided, keep `dtype`
                dtype = dtype == "auto" ? torch_dtype : dtype;
            }

            if (model_kwargs.ContainsKey("torch_dtype") || model_kwargs.ContainsKey("dtype"))
            {
                if (model_kwargs.ContainsKey("torch_dtype"))
                {
                    LogHelper.LogWarnning("`torch_dtype` is deprecated! Use `dtype` instead!");
                }

                // If the user did not explicitly provide `dtype` (i.e. the function default "auto" is still
                // present) but a value is supplied inside `model_kwargs`, we silently defer to the latter instead of
                // raising. This prevents false positives like providing `dtype` only via `model_kwargs` while the
                // top-level argument keeps its default value "auto".
                if (dtype == "auto")
                {
                    dtype = null;
                }
                else
                {
                    throw new ValueError(@"You cannot use both `pipeline(... dtype=..., model_kwargs={""dtype"":...})` as those" +
                                         " arguments might conflict, use only one.)");
                }
            }

            if (dtype is not null)
            {
                if (dtype is string)
                {
                    dtype = torch.get_default_dtype();
                }

                model_kwargs["dtype"] = dtype;
            }

            var model_name = model is string ? model as string : null;

            // Load the correct model if possible
            if (model is string)
            {
                var model_classes = targeted_task["pt"];

                if (model_classes is Type)
                {
                    model_classes = new List<Type>() { model_classes };
                }

                model_kwargs.update(kwargs);
                model_kwargs.update(hub_kwargs);

                model = await @base.Utils.load_model((adapter_path is not null ? adapter_path : model as string),
                                    config: config as PreTrainedConfig,
                                    model_classes: model_classes,
                                    task: task,
                                    model_kwargs: model_kwargs);
            }

            hub_kwargs["_commit_hash"] = model.config._commit_hash;

            if (pipeline_class is null)
            {
                throw new RuntimeError("Failed to resolve a pipeline class.");
            }

            Pipeline pipeline_instance = Activator.CreateInstance(pipeline_class, kwargs) as Pipeline;

            var load_tokenizer = pipeline_instance.getattr<bool>("_load_tokenizer");
            var load_image_processor = pipeline_instance.getattr<bool>("_load_image_processor");
            var load_video_processor = pipeline_instance.getattr<bool>("_load_video_processor");
            var load_feature_extractor = pipeline_instance.getattr<bool>("_load_feature_extractor");
            var load_processor = pipeline_instance.getattr<bool>("_load_processor");

            tokenizer = await _resolve_tokenizer(
                        tokenizer: tokenizer,
                        load_tokenizer: load_tokenizer,
                        use_fast: use_fast,
                        model_name: model_name,
                        config: config,
                        task: task,
                        hub_kwargs: hub_kwargs.clone(),
                        model_kwargs: model_kwargs.clone()
                    );

            image_processor = await _resolve_image_processor(
                        image_processor: image_processor,
                        feature_extractor: feature_extractor,
                        load_image_processor: load_image_processor,
                        model_name: model_name,
                        config: config,
                        task: task,
                        hub_kwargs: hub_kwargs.clone(),
                        model_kwargs: model_kwargs.clone()
                    );

            feature_extractor = await _resolve_feature_extractor(
                        feature_extractor: feature_extractor,
                        load_feature_extractor: load_feature_extractor,
                        model_name: model_name,
                        config: config,
                        task: task,
                        hub_kwargs: hub_kwargs.clone(),
                        model_kwargs: model_kwargs.clone(),
                        kwargs: kwargs.clone(),
                        pretrained_model_name_or_path: pretrained_model_name_or_path
                    );

            processor = await _resolve_processor(
                        processor: processor,
                        load_processor: load_processor,
                        model_name: model_name,
                        config: config,
                        task: task,
                        hub_kwargs: hub_kwargs.clone(),
                        model_kwargs: model_kwargs.clone()
                    );

            video_processor = await _resolve_video_processor(
                        video_processor: video_processor,
                        load_video_processor: load_video_processor,
                        model_name: model_name,
                        config: config,
                        task: task,
                        hub_kwargs: hub_kwargs.clone(),
                        model_kwargs: model_kwargs.clone()
                    );

            if (tokenizer is not null)
            {
                kwargs["tokenizer"] = tokenizer;
            }

            if (feature_extractor is not null)
            {
                kwargs["feature_extractor"] = ObjectHelper.IsTuple(feature_extractor)? feature_extractor.Item1: feature_extractor;
            }

            if (dtype is not null)
            {
                kwargs["dtype"] = dtype;
            }

            if (image_processor is not null)
            {
                kwargs["image_processor"] = image_processor;
            }

            if (video_processor is not null)
            {
                kwargs["video_processor"] = video_processor;
            }

            if (device is not null)
            {
                kwargs["device"] = device;
            }

            if (processor is not null)
            {
                kwargs["processor"] = processor;
            }

            ConstructorInfo constructorInfo = pipeline_class.GetConstructors().FirstOrDefault(item => item.GetParameters().Length > 1);

            if (constructorInfo != null)
            {
                var parameters = constructorInfo.GetParameters();
                var callingParameters = new List<object>();

                foreach (ParameterInfo parameter in parameters)
                {
                    string name = parameter.Name;

                    if(name == "model")
                    {
                        callingParameters.Add(model);
                    }
                    else if(name == "task")
                    {
                        callingParameters.Add(task);
                    }
                    else if(name == "kwargs")
                    {
                        callingParameters.Add(kwargs);
                    }
                    else if(kwargs.ContainsKey(name))
                    {
                        callingParameters.Add(kwargs[name]);
                    }
                    else
                    {
                        callingParameters.Add(parameter.DefaultValue);
                    }
                }

                return constructorInfo.Invoke(callingParameters.ToArray()) as Pipeline;               
            }
            else
            {
                throw new Exception($"No constructor found for class {pipeline_class.Name}");
            }            
        }

        public static async Task<string> get_task(string model, string token = null)
        {
            if (constants.is_offline_mode())
            {
                throw new RuntimeError("You cannot infer task automatically within `pipeline` when using offline mode");
            }

            ModelInfo info = null;

            try
            {
                info = await utils.hub.hf_api().model_info(model, token: token);
            }
            catch (Exception e)
            {
                throw new RuntimeError($"Instantiating a pipeline without a task set raised an error: {e}");
            }

            if (string.IsNullOrEmpty(info.pipeline_tag))
            {
                throw new RuntimeError($"The model {model} does not seem to have a correct `pipeline_tag` set to infer the task automatically");
            }

            var task = info.pipeline_tag;

            return task;
        }

        public static (Dictionary<string, dynamic>, Dictionary<string, string>) clean_custom_task(Dictionary<string, dynamic> task_info)
        {
            if (task_info.ContainsKey("impl"))
            {
                throw new RuntimeError("This model introduces a custom pipeline without specifying its implementation.");
            }

            List<string> pt_class_names = task_info.GetValueOrDefault("pt") ?? new List<string>();

            task_info["pt"] = pt_class_names.Select(item => Type.GetType(item)).ToList(); ////to do

            return (task_info, null);
        }

        /// <summary>
        /// Checks an incoming task string, to validate it's correct and return the default Pipeline and Model classes, and
        /// default models if they exist.
        /// </summary>
        /// <param name="task"></param>
        /// <returns></returns>
        public static (string, Dictionary<string, dynamic>, Dictionary<string, string>) check_task(string task)
        {
            return PIPELINE_REGISTRY.check_task(task);
        }

        /// <summary>
        /// Resolve and optionally load the tokenizer required by the pipeline class.
        /// </summary>
        /// <param name="tokenizer"></param>
        /// <param name="load_tokenizer"></param>
        /// <param name="use_fast"></param>
        /// <param name="config"></param>
        /// <param name="task"></param>
        /// <param name="hub_kwargs"></param>
        /// <param name="model_kwargs"></param>
        private static async Task<PreTrainedTokenizerBase> _resolve_tokenizer(PreTrainedTokenizerBase tokenizer, dynamic load_tokenizer, bool use_fast, string model_name, dynamic config, string task,
                                               Dictionary<string, dynamic> hub_kwargs, Dictionary<string, dynamic> model_kwargs)
        {
            Func<dynamic, Task<dynamic>> load = async (tokenizer) =>
            {
                tokenizer = _infer_pipeline_component(
                        tokenizer,
                        model_name,
                        config,
                        "Impossible to guess which tokenizer to use. Please provide a PreTrainedTokenizer class or a path/identifier to a pretrained tokenizer."
                    );

                if (!(tokenizer is string || ObjectHelper.IsTuple(tokenizer)))
                {
                    return tokenizer;
                }

                var result = _get_tokenizer_loading_kwargs(tokenizer, use_fast, model_kwargs);

                string tokenizer_identifier = result.Item1;
                Dictionary<string, dynamic> tokenizer_kwargs = result.Item2;
                bool tokenizer_use_fast = result.Item3;

                tokenizer_kwargs["_from_pipeline"] = task;
                tokenizer_kwargs["use_fast"] = tokenizer_use_fast;
                tokenizer_kwargs.update(hub_kwargs);

                return await AutoTokenizer.from_pretrained(
                   tokenizer_identifier,
                   kwargs: tokenizer_kwargs.clone()
               );
            };

            return await _load_pipeline_component(load_tokenizer, tokenizer, load);
        }

        /// <summary>
        /// Normalize tokenizer tuple/string inputs into `AutoTokenizer.from_pretrained` kwargs.
        /// </summary>
        /// <param name="tokenizer"></param>
        /// <param name="use_fast"></param>
        /// <param name="model_kwargs"></param>
        /// <returns></returns>
        private static (string, Dictionary<string, dynamic>, bool) _get_tokenizer_loading_kwargs(dynamic tokenizer, bool use_fast, Dictionary<string, dynamic> model_kwargs)
        {
            string tokenizer_identifier = null;
            Dictionary<string, dynamic> tokenizer_kwargs = null;
            bool tokenizer_use_fast = false;

            if (ObjectHelper.IsTuple(tokenizer))
            {
                tokenizer_identifier = tokenizer.Item1;
                tokenizer_kwargs = tokenizer.Item2.clone();
                tokenizer_use_fast = tokenizer_kwargs.pop("use_fast", use_fast);
            }
            else
            {
                tokenizer_identifier = tokenizer;
                tokenizer_kwargs = model_kwargs.clone();
                tokenizer_kwargs.pop("torch_dtype", null);
                tokenizer_kwargs.pop("dtype", null);
                tokenizer_use_fast = use_fast;
            }

            return (tokenizer_identifier, tokenizer_kwargs, tokenizer_use_fast);
        }

        /// <summary>
        /// Infer a component identifier from explicit input, then model/config fallbacks.
        /// </summary>
        /// <param name="component"></param>
        /// <param name="model_name"></param>
        /// <param name="config"></param>
        /// <param name="error_message"></param>
        /// <param name="fallback_component"></param>
        /// <returns></returns>
        private static dynamic _infer_pipeline_component(dynamic component, string model_name, dynamic config, string error_message, dynamic fallback_component = null)
        {
            if (component is not null)
            {
                return component;
            }

            if (model_name is string)
            {
                return model_name;
            }

            if (config is string)
            {
                return config;
            }

            if (fallback_component is not null)
            {
                return fallback_component;
            }

            throw new Exception(error_message);
        }

        /// <summary>
        /// Resolve and optionally load the image processor for vision-capable pipelines.
        /// </summary>
        /// <param name="image_processor"></param>
        /// <param name="feature_extractor"></param>
        /// <param name="load_image_processor"></param>
        /// <param name="model_name"></param>
        /// <param name="config"></param>
        /// <param name="task"></param>
        /// <param name="hub_kwargs"></param>
        /// <param name="model_kwargs"></param>
        private static async Task<dynamic> _resolve_image_processor(dynamic image_processor, dynamic feature_extractor, dynamic load_image_processor,
                               string model_name, dynamic config, string task, Dictionary<string, dynamic> hub_kwargs, Dictionary<string, dynamic> model_kwargs)
        {
            Func<dynamic, Task<dynamic>> load = async (image_processor) =>
            {
                image_processor = _infer_pipeline_component(
                        image_processor,
                        model_name,
                        config,
                        "Impossible to guess which image processor to use. Please provide a PreTrainedImageProcessor class or a path/identifier to a pretrained image processor.",
                        fallback_component: feature_extractor is BaseImageProcessor ? feature_extractor : null
                    );

                if (!(image_processor is string || ObjectHelper.IsTuple(image_processor)))
                {
                    return image_processor;
                }

                model_kwargs["_from_pipeline"] = task;
                model_kwargs.update(hub_kwargs);

                return await AutoImageProcessor.from_pretrained(image_processor, kwargs: model_kwargs.clone());
            };

            return await _load_pipeline_component(load_image_processor, image_processor, load);
        }

        private static async Task<dynamic> _resolve_video_processor(dynamic video_processor, dynamic load_video_processor,
                            string model_name, dynamic config, string task, Dictionary<string, dynamic> hub_kwargs, Dictionary<string, dynamic> model_kwargs)
        {
            Func<dynamic, Task<dynamic>> load = async (video_processor) =>
            {
                video_processor = _infer_pipeline_component(
                        video_processor,
                        model_name,
                        config,
                        "Impossible to guess which video processor to use. Please provide a BaseVideoProcessor class or a path/identifier to a pretrained video processor."
                    );

                if (!(video_processor is string || ObjectHelper.IsTuple(video_processor)))
                {
                    return video_processor;
                }

                model_kwargs["_from_pipeline"] = task;
                model_kwargs.update(hub_kwargs);

                return await AutoVideoProcessor.from_pretrained(video_processor, kwargs: model_kwargs);
            };

            return await _load_pipeline_component(load_video_processor, video_processor, load);
        }

        private static async Task<dynamic> _resolve_processor(dynamic processor, dynamic load_processor,
                            string model_name, dynamic config, string task, Dictionary<string, dynamic> hub_kwargs, Dictionary<string, dynamic> model_kwargs)
        {
            Func<dynamic, Task<dynamic>> load = async (processor) =>
            {
                processor = _infer_pipeline_component(
                        processor,
                        model_name,
                        config,
                        "Impossible to guess which processor to use. Please provide a processor instance or a path/identifier to a processor."
                    );

                if (!(processor is string || ObjectHelper.IsTuple(processor)))
                {
                    return processor;
                }

                model_kwargs["_from_pipeline"] = task;
                model_kwargs.update(hub_kwargs);

                processor = await AutoProcessor.from_pretrained(processor, kwargs: model_kwargs);

                if (processor is not ProcessorMixin)
                {
                    throw new TypeError("Processor was loaded, but it is not an instance of `ProcessorMixin`. " +
                        $"Got type `{processor.GetName()}` instead. Please check that you specified " +
                        "correct pipeline task for the model and model has processor implemented and saved.");
                }

                return processor;
            };

            return await _load_pipeline_component(load_processor, processor, load);
        }

        /// <summary>
        /// Resolve and optionally load the feature extractor, including CTC decoder side-loading.
        /// </summary>
        /// <param name="feature_extractor"></param>
        /// <param name="load_feature_extractor"></param>
        /// <param name="model_name"></param>
        /// <param name="config"></param>
        /// <param name="task"></param>
        /// <param name="hub_kwargs"></param>
        /// <param name="model_kwargs"></param>
        /// <param name="kwargs"></param>
        /// <param name="pretrained_model_name_or_path"></param>
        /// <returns></returns>
        private static async Task<dynamic> _resolve_feature_extractor(dynamic feature_extractor, dynamic load_feature_extractor, string model_name, dynamic config,
                                                          string task, Dictionary<string, dynamic> hub_kwargs, Dictionary<string, dynamic> model_kwargs,
                                                          Dictionary<string, dynamic> kwargs, string pretrained_model_name_or_path)
        {
            Func<dynamic, Task<dynamic>> load = async (feature_extractor) =>
            {
                feature_extractor = _infer_pipeline_component(
                        feature_extractor,
                        model_name,
                        config,
                        "Impossible to guess which feature extractor to use. Please provide a PreTrainedFeatureExtractor class or a path/identifier to a pretrained feature extractor.",
                        fallback_component: feature_extractor is BaseImageProcessor ? feature_extractor : null
                    );

                if (!(feature_extractor is string || ObjectHelper.IsTuple(feature_extractor)))
                {
                    return feature_extractor;
                }

                model_kwargs["_from_pipeline"] = task;
                model_kwargs.update(hub_kwargs);

                feature_extractor = await AutoFeatureExtractor.from_pretrained(feature_extractor, kwargs: model_kwargs);

                await _maybe_load_ctc_decoder(model_name, hub_kwargs, kwargs, pretrained_model_name_or_path);

                return feature_extractor;
            };

            return await _load_pipeline_component(load_feature_extractor, feature_extractor, load);
        }

        /// <summary>
        /// Attach a pyctcdecode decoder when the loaded feature extractor declares an LM-backed processor.
        /// </summary>
        /// <param name="model_name"></param>
        /// <param name="hub_kwargs"></param>
        /// <param name="kwargs"></param>
        /// <param name="pretrained_model_name_or_path"></param>
        private static async Task _maybe_load_ctc_decoder(string model_name, Dictionary<string, dynamic> hub_kwargs, Dictionary<string, dynamic> kwargs, string pretrained_model_name_or_path)
        {
            var result = await FeatureExtractionMixin.get_feature_extractor_dict(pretrained_model_name_or_path ?? model_name, kwargs: hub_kwargs.clone());

            var config_dict = result.Item1;

            var processor_class = config_dict.get<string>("processor_class", null);

            if (processor_class is null || !processor_class.EndsWith("WithLM") || !(model_name is string))
            {
                return;
            }

            ////to do
        }

        /// <summary>
        /// Load an optional pipeline component, preserving the original soft-failure behavior.
        /// </summary>
        /// <param name="load_flag"></param>
        /// <param name="component"></param>
        /// <param name="loader"></param>
        /// <returns></returns>
        private static async Task<dynamic> _load_pipeline_component(dynamic load_flag, dynamic component, Func<dynamic, dynamic> loader)
        {
            if (!((load_flag == true || load_flag is null)))
            {
                return component;
            }

            try
            {
                return await loader(component);
            }
            catch (Exception ex)
            {
                if (load_flag == true || (load_flag is not null && load_flag != false))
                {
                    throw ex;
                }

                return null;
            }
        }
    }
}
