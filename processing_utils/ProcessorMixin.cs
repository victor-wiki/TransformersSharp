using HuggingFaceHubSharp;
using HuggingFaceHubSharp.errors;
using Newtonsoft.Json;
using NumSharp;
using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;
using System.Reflection;
using System.Text.RegularExpressions;
using TransformersSharp.Extension;
using TransformersSharp.feature_extraction_utils;
using TransformersSharp.Model;
using TransformersSharp.modeling_utils;
using TransformersSharp.models.auto;
using TransformersSharp.tokenization_utils;
using TransformersSharp.utils;
using Type = System.Type;
using TypeError = PyException.common.TypeError;
using ValueError = PyException.common.ValueError;
using OSError = PyException.common.OSError;

namespace TransformersSharp.processing_utils
{
    /// <summary>
    /// This is a mixin used to provide saving/loading functionality for all processor classes.
    /// </summary>
    public class ProcessorMixin : PushToHubMixin
    {
        // Names need to be attr_class for attr in attributes
        private dynamic _auto_class = null;
        private ProcessingKwargs valid_processor_kwargs = new ProcessingKwargs();
        private readonly string[] skip_tensor_conversion = ["video_metadata", "text_replacement_offsets"];

        private dynamic _audio_processor => this.getattr<dynamic>("audio_processor", this.getattr<object>("feature_extractor", null));

        // Dynamically set sub-processor attributes. Not every processor has all of these;
        // they are populated via setattr in __init__ based on each subclass's `attributes`.
        public PreTrainedTokenizerBase tokenizer { get; set; }
        public dynamic feature_extractor { get; set; }
        public dynamic image_processor { get; set; }
        public dynamic video_processor { get; set; }
        public dynamic chat_template { get; set; }

        // Input names returned always by subprocessors but not used in model's `forward`
        public string[] unused_input_names { get; set; } = [];

        public List<int?> image_token_ids
        {
            get
            {
                var _image_token_ids = this.getattr<List<int?>>("_image_token_ids", null);

                if (_image_token_ids != null && _image_token_ids.Count > 0)
                {
                    return _image_token_ids;
                }

                return new List<int?>() { this.getattr<int?>("image_token_id", null) };
            }
        }

        public List<int?> video_token_ids
        {
            get
            {
                var _video_token_ids = this.getattr<List<int?>>("_video_token_ids", null);

                if (_video_token_ids != null && _video_token_ids.Count > 0)
                {
                    return _video_token_ids;
                }

                return new List<int?>() { this.getattr<int?>("video_token_id", null) };
            }
        }

        public List<int?> audio_token_ids
        {
            get
            {
                var _audio_token_ids = this.getattr<List<int?>>("_audio_token_ids", null);

                if (audio_token_ids != null && _audio_token_ids.Count > 0)
                {
                    return _audio_token_ids;
                }

                return new List<int?>() { this.getattr<int?>("audio_token_id", null) };
            }
        }

        public ProcessorMixin(List<dynamic> args = null, Dictionary<string, dynamic> kwargs = null)
        {
            args ??= new List<dynamic>();
            kwargs ??= new Dictionary<string, dynamic>();

            // First, extract chat template from kwargs. It can never be a positional arg
            this.chat_template = kwargs.GetValueOrDefault("chat_template", null);

            // Check audio tokenizer for its class but do not treat it as attr to avoid saving weights
            dynamic audio_tokenizer = kwargs.GetValueOrDefault("audio_tokenizer", null);

            if (audio_tokenizer != null)
            {
                var proper_class = this.check_argument_for_proper_class("audio_tokenizer", audio_tokenizer);

                if (!(import_utils.is_torch_available() && audio_tokenizer is PreTrainedAudioTokenizerBase))
                {
                    throw new ValueError($"Tried to use `{proper_class}` for audio tokenization. However, this class is not" +
                        " registered for audio tokenization.");
                }

                this.setattr("audio_tokenizer", audio_tokenizer as object);
            }

            // Sanitize args and kwargs
            var attributes = get_attributes(this.GetType());

            foreach (var key in kwargs.Keys)
            {
                if (!attributes.Contains(key))
                {
                    throw new TypeError($"Unexpected keyword argument {key}.");
                }
            }

            int i = 0;

            foreach (var attr in attributes)
            {
                if (kwargs.ContainsKey(attr))
                {
                    throw new TypeError($"Got multiple values for argument {attr}.");
                }
                else if (i < args.Count)
                {
                    kwargs[attr] = args[i];
                }

                i++;
            }

            if (kwargs.Count != attributes.Count)
            {
                throw new ValueError($"This processor requires {attributes.Count} arguments: {string.Join(" ,", attributes)}. Got " +
                    $"{args.Count} arguments instead.");
            }

            // Check each arg is of the proper class (this will also catch a user initializing in the wrong order)
            foreach (var item in kwargs)
            {
                var attribute_name = item.Key;
                object arg = item.Value;

                this.check_argument_for_proper_class(attribute_name, arg);
                this.setattr(attribute_name, arg);
            }
        }

        public BatchFeature call(dynamic images, dynamic text, dynamic videos, dynamic audio, Dictionary<string, dynamic> kwargs)
        {
            var result = this.prepare_inputs_layout(images: images, text: text, videos: videos, audio: audio, kwargs: kwargs.clone());

            this.validate_inputs(images: result.images, text: result.text, videos: result.videos, audio: result.audio, kwargs: kwargs.clone());

            var merged_kwargs = this.merge_kwargs(this.valid_processor_kwargs, tokenizer_init_kwargs: this.hasattr("tokenizer") ? this.tokenizer.init_kwargs : new Dictionary<string, dynamic>(), kwargs: kwargs.clone());

            var processed_images = new Dictionary<string, dynamic>();
            var processed_videos = new Dictionary<string, dynamic>();
            var processed_audio = new Dictionary<string, dynamic>();

            var images_replacements = new List<string>();
            var videos_replacements = new List<string>();
            var audio_replacements = new List<string>();

            if (result.images is not null && this.hasattr("image_processor"))
            {
                var imgResult = this._process_images(result.images, merged_kwargs["images_kwargs"]);

                processed_images = imgResult.processed_images;
                images_replacements = imgResult.image_replacements;
            }

            if (result.videos is not null && this.hasattr("video_processor"))
            {
                var videoResult = this._process_videos(result.videos, merged_kwargs["videos_kwargs"]);

                processed_videos = videoResult.processed_videos;
                videos_replacements = videoResult.video_replacements;
            }

            if (result.audio is not null && this.hasattr("audio_processor"))
            {
                var audioResult = this._process_audio(result.audio, merged_kwargs["audio_kwargs"]);

                processed_audio = audioResult.processed_audio;
                audio_replacements = audioResult.audio_replacements;
            }

            var text_inputs = new BatchFeature();

            var return_tensors = merged_kwargs["text_kwargs"].GetValueOrDefault("return_tensors", null);

            if (this.getattr<object>("tokenizer", null) is not null && result.text is not null)
            {
                var return_mm_token_type_ids = merged_kwargs["text_kwargs"].pop("return_mm_token_type_ids", false);

                var return_text_replacement_offsets = merged_kwargs["text_kwargs"].pop("return_text_replacement_offsets", false);

                var replacements = this.get_text_with_replacements(result.text, images_replacements, videos_replacements, audio_replacements);
                text = replacements.Item1;
                var text_replacement_offsets = replacements.Item2;

                text_inputs = this.tokenizer.call(text, null, null, null, kwagrs: merged_kwargs["text_kwargs"]); ////to do

                this._check_special_mm_tokens(text, text_inputs, modalities: new List<string>() { "image", "video", "audio" });

                if (return_text_replacement_offsets)
                {
                    text_inputs["text_replacement_offsets"] = text_replacement_offsets;
                }

                if (return_mm_token_type_ids)
                {
                    text_inputs["mm_token_type_ids"] = this.create_mm_token_type_ids(text_inputs["input_ids"]);
                }
            }

            // Pop unused keys from the inputs, e.g. inputs used only to compute number of image tokens
            var data = new Dictionary<string, dynamic>();
            data.update(text_inputs);
            data.update(processed_images);
            data.update(processed_videos);
            data.update(processed_audio);

            data = data.Where(item => !this.unused_input_names.Contains(item.Key)).ToDictionary();

            if (!kwargs.GetValueOrDefault("return_metadata"))
            {
                data.pop("video_metadata", null);
            }

            return new BatchFeature(data, tensor_type: return_tensors, skip_tensor_conversion: this.skip_tensor_conversion.ToList());
        }

        /// <summary>
        /// Normalize and prefetch inputs before processing. Wraps text in a list for multimodal
        /// processors, fetches remote images and audio if URLs are provided, and ensures audio
        /// is properly batched. Returns the normalized `(images, text, videos, audio)` tuple.
        /// </summary>
        /// <param name="images"></param>
        /// <param name="text"></param>
        /// <param name="videos"></param>
        /// <param name="audio"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public (dynamic images, dynamic text, dynamic videos, dynamic audio) prepare_inputs_layout(dynamic images, dynamic text, dynamic videos, dynamic audio, Dictionary<string, dynamic> kwargs)
        {
            // To support BC with models in pre-MLLM era, don't wrap text in list
            if (this.all_special_multimodal_tokens().Count > 0 && text is not null)
            {
                if (text is string)
                {
                    text = new List<string>() { text };
                }

                //avoid in-place updates on text
                text = text.ToList();
            }

            if (audio is not null && this._audio_processor is not null)
            {
                var sampling_rate = kwargs.GetValueOrDefault("sampling_rate", (int)this._audio_processor.sampling_rate);
                audio = this._audio_processor.fetch_audio(audio, sampling_rate = sampling_rate);
                audio = audio_utils.make_list_of_audio(audio);
            }

            if (images is not null && this.hasattr("image_processor"))
            {
                images = this.image_processor.fetch_images(images);
            }

            return (images, text, videos, audio);
        }

        /// <summary>
        /// Validate that at least one input is provided and that no deprecated keyword arguments
        /// are used. Raises ``ValueError`` otherwise.
        /// 
        /// Override when the processor needs additional validation on the input args.
        /// </summary>
        /// <param name="images"></param>
        /// <param name="text"></param>
        /// <param name="videos"></param>
        /// <param name="audio"></param>
        /// <param name="kwargs"></param>
        public void validate_inputs(dynamic images, dynamic text, dynamic videos, dynamic audio, Dictionary<string, dynamic> kwargs)
        {
            if (kwargs.ContainsKey("audios") && audio is null)
            {
                throw new ValueError("You passed keyword argument `audios` which is deprecated. Please use `audio` instead.");
            }

            if (images is null && text is null && videos is null && audio is null)
            {
                throw new ValueError($"You need to provide at least one input to call {this.GetType().Name}");
            }
        }

        public List<string> all_special_multimodal_tokens()
        {
            var special_mm_tokens = new List<string>();

            foreach (var modality in ArrayHelper.GetArray("image", "video", "audio"))
            {
                var value = this.getattr<string>($"{modality}_token", null);

                if (value is not null)
                {
                    special_mm_tokens.Add(value);
                }
            }

            return special_mm_tokens;
        }

        public static async Task<ProcessorMixin> from_pretrained(
                            string pretrained_model_name_or_path,
                            string cache_dir = null,
                            bool force_download = false,
                            bool local_files_only = false,
                            dynamic token = null,
                            string revision = "main",
                            Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            kwargs["cache_dir"] = cache_dir;
            kwargs["force_download"] = force_download;
            kwargs["local_files_only"] = local_files_only;
            kwargs["revision"] = revision;

            if (token != null)
            {
                kwargs["token"] = token;
            }

            // Get processor_dict first so we can use it to instantiate non-tokenizer sub-processors
            var (processor_dict, instantiation_kwargs) = await get_processor_dict(pretrained_model_name_or_path, kwargs.clone());

            Type callingType = kwargs.pop("cls", typeof(ProcessorMixin));

            var args = await _get_arguments_from_pretrained(callingType, pretrained_model_name_or_path, processor_dict, kwargs.clone());

            instantiation_kwargs["cls"] = callingType;

            var result = from_args_and_dict(args, processor_dict, instantiation_kwargs);

            return result.Item1;
        }

        /// <summary>
        /// Simple preprocessing includes calling the `subprocessor` and optionally
        /// building placeholder strings. Each processor can override and add their
        /// own special pre/post processing on top, e.g. see `audioflamingo`
        /// </summary>
        /// <param name="images"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        private (Dictionary<string, dynamic> processed_images, List<dynamic> image_replacements) _process_images(dynamic images, Dictionary<string, dynamic> kwargs)
        {
            var processed_images = this.image_processor(images, kwargs);

            var image_replacements = new List<dynamic>();

            if (this.getattr<object>("image_token", null) is not null)
            {
                // Some processors use nested struct, we need to flatten back if needed
                images = image_utils.make_flat_list_of_images(images);

                foreach (var idx in RangeHelper.GetRange(images.Count))
                {
                    var replacement_text = this.replace_image_token(processed_images, image_idx: idx, kwargs: kwargs.clone());

                    image_replacements.Add(replacement_text);
                }
            }

            return (processed_images, image_replacements);
        }

        private (dynamic processed_videos, dynamic video_replacements) _process_videos(dynamic videos, Dictionary<string, dynamic> kwargs)
        {
            var processed_videos = this.video_processor(videos, kwargs);

            var video_replacements = new List<dynamic>();

            if (this.getattr<object>("video_token", null) is not null)
            {
                videos = video_utils.make_batched_videos(videos);

                foreach (var idx in RangeHelper.GetRange(videos.Count))
                {
                    var replacement_text = this.replace_image_token(processed_videos, image_idx: idx, kwargs: kwargs.clone());

                    video_replacements.Add(replacement_text);
                }
            }

            return (processed_videos, video_replacements);
        }

        private (dynamic processed_audio, dynamic audio_replacements) _process_audio(dynamic audio, Dictionary<string, dynamic> kwargs)
        {
            var processed_audio = this._audio_processor(audio, kwargs);

            var audio_replacements = new List<dynamic>();

            if (this.getattr<object>("audio_token", null) is not null)
            {
                foreach (var idx in RangeHelper.GetRange(audio.Count))
                {
                    var replacement_text = this.replace_audio_token(processed_audio, audio_idx: idx, kwargs: kwargs);

                    audio_replacements.Add(replacement_text);
                }
            }

            return (processed_audio, audio_replacements);
        }

        /// <summary>
        /// To be overridden by each model's processor if they need to add placeholder tokens
        /// </summary>
        /// <param name="image_inputs"></param>
        /// <param name="image_idx"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        /// <exception cref="NotImplementedException"></exception>
        public string replace_image_token(Dictionary<string, dynamic> image_inputs, int image_idx, Dictionary<string, dynamic> kwargs)
        {
            throw new NotImplementedException();
        }

        public string replace_video_token(Dictionary<string, dynamic> video_inputs, int video_idx, Dictionary<string, dynamic> kwargs)
        {
            throw new NotImplementedException();
        }

        public string replace_audio_token(Dictionary<string, dynamic> audio_inputs, int audio_idx, Dictionary<string, dynamic> kwargs)
        {
            throw new NotImplementedException();
        }

        /// <summary>
        /// Instantiates a type of [`~processing_utils.ProcessingMixin`] from a Python dictionary of parameters.
        /// </summary>
        /// <param name="ars"></param>
        /// <param name="processor_dict"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public static (ProcessorMixin, Dictionary<string, dynamic>) from_args_and_dict(List<dynamic> args, Dictionary<string, dynamic> processor_dict, Dictionary<string, dynamic> kwargs)
        {
            processor_dict = processor_dict.clone();

            var return_unused_kwargs = kwargs.pop("return_unused_kwargs", false);

            // We have to pop up some unused (but specific) kwargs and then validate that it doesn't contain unused kwargs
            // If we don't pop, some specific kwargs will raise a warning or error

            Type cls = kwargs.pop("cls", typeof(ProcessorMixin));

            foreach (var unused_kwarg in Enumerable.Concat(get_attributes(cls).ToArray(), ["auto_map", "processor_class"]))
            {
                processor_dict.pop(unused_kwarg, null);
            }

            // override processor_dict with given kwargs
            processor_dict.update(kwargs);

            // check if there is an overlap between args and processor_dict
            var accepted_args_and_kwargs = cls.GetConstructors().FirstOrDefault().GetParameters().Select(item => item.Name).ToList();

            // validate both processor_dict and given kwargs
            Dictionary<string, dynamic> unused_kwargs = null;
            Dictionary<string, dynamic> valid_kwargs = null;

            if (cls == typeof(ProcessorMixin) || cls.IsSubclassOf(typeof(ProcessorMixin)))
            {
                var result = ProcessorMixin.validate_init_kwargs(processor_config: processor_dict, valid_kwargs: accepted_args_and_kwargs);

                unused_kwargs = result.Item1;
                valid_kwargs = result.Item2;
            }

            // update args that are already in processor_dict to avoid duplicate arguments
            var args_to_update = new Dictionary<int, dynamic>();

            int i = 0;
            foreach (var arg in accepted_args_and_kwargs)
            {
                if (valid_kwargs.ContainsKey(arg) && i < args.Count)
                {
                    args_to_update.Add(i, valid_kwargs.pop(arg));
                }

                i++;
            }

            var new_args = new List<dynamic>();

            foreach (var arg in args)
            {
                new_args.Add(args_to_update.GetValueOrDefault(i, arg as object));
            }

            // instantiate processor with used (and valid) kwargs only
            var processor = Activator.CreateInstance(cls, new_args[0], new_args[1], valid_kwargs);

            LogHelper.LogInfo($"Processor {processor}");

            return (processor, return_unused_kwargs ? unused_kwargs : null);
        }

        /// <summary>
        ///  Checks the passed argument's class against the expected transformers class. In case of an unexpected
        ///  mismatch between expected and actual class, an error is raise. Otherwise, the proper retrieved class
        ///  is returned.
        /// </summary>
        /// <param name="argument_name"></param>
        /// <param name="argument"></param>
        /// <returns></returns>
        private List<dynamic> check_argument_for_proper_class(string argument_name, dynamic argument)
        {
            // If the exact attribute name is not in the mapping, use its canonical modality
            // (e.g., "encoder_tokenizer" -> "tokenizer")
            if (!ProcessingUtils.MODALITY_TO_BASE_CLASS_MAPPING.ContainsKey(argument_name))
            {
                argument_name = _get_modality_for_attribute(argument_name);
            }

            var class_name = ProcessingUtils.MODALITY_TO_BASE_CLASS_MAPPING.GetValueOrDefault(argument_name);

            var proper_class = new List<dynamic>();

            if (ObjectHelper.IsTuple(class_name))
            {
                foreach (var n in TupleHelper.GetTupleItems(class_name))
                {
                    if (n != null)
                    {
                        proper_class.Add(get_possibly_dynamic_module(n));
                    }
                }
            }
            else
            {
                proper_class.Add(get_possibly_dynamic_module(class_name));
            }

            return proper_class;
        }

        /// <summary>
        /// Get the canonical modality type for a given attribute name.
        /// 
        /// For example:
        /// - "image_processor" -> "image_processor"
        /// - "encoder_image_processor" -> "image_processor"
        /// - "text_tokenizer" -> "tokenizer"
        /// - "my_feature_extractor" -> "feature_extractor"
        /// </summary>
        /// <param name="attribute_name"></param>
        /// <returns></returns>
        private static string _get_modality_for_attribute(string attribute_name)
        {
            foreach (var modality in ProcessingUtils.MODALITY_TO_AUTOPROCESSOR_MAPPING.keys)
            {
                if (attribute_name.Contains(modality))
                {
                    return modality;
                }
            }

            throw new Exception($"Cannot determine modality for attribute '{attribute_name}'. {Environment.NewLine} Attribute name must contain one of: {ProcessingUtils.MODALITY_TO_AUTOPROCESSOR_MAPPING.keys.ToFridenlyString()}");
        }

        /// <summary>
        /// From a `pretrained_model_name_or_path`, resolve to a dictionary of parameters, to be used for instantiating a
        /// processor of type [`~processing_utils.ProcessingMixin`] using `from_args_and_dict`.
        /// </summary>
        /// <param name="pretrained_model_name_or_path">The identifier of the pre-trained checkpoint from which we want the dictionary of parameters.</param>
        /// <param name="kwargs"></param>
        /// <returns>`tuple[Dict, Dict]`: The dictionary(ies) that will be used to instantiate the processor object.</returns>
        public static async Task<(Dictionary<string, dynamic>, Dictionary<string, dynamic>)> get_processor_dict(string pretrained_model_name_or_path, Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            // holding a copy for optionally loading the audio tokenizer (if available)
            var audio_tokenizer_kwargs = kwargs.clone(); //to do

            var cache_dir = kwargs.pop("cache_dir", null);
            var force_download = kwargs.pop("force_download", false);
            var proxies = kwargs.pop("proxies", null);
            var token = kwargs.pop("token", null);
            var local_files_only = kwargs.pop("local_files_only", false);
            var revision = kwargs.pop("revision", null);
            var subfolder = kwargs.pop("subfolder", "");

            var from_pipeline = kwargs.pop("_from_pipeline", null);
            var from_auto_class = kwargs.pop("_from_auto", false);

            var user_agent = new Dictionary<string, dynamic>() { { "file_type", "processor" }, { "from_auto_class", from_auto_class } };

            if (from_pipeline != null)
            {
                user_agent["using_pipeline"] = from_pipeline;
            }

            if (constants.is_offline_mode() && local_files_only != true)
            {
                LogHelper.LogInfo("Offline mode: forcing local_files_only=True");
                local_files_only = true;
            }

            bool is_local = Directory.Exists(pretrained_model_name_or_path);
            string processor_file = null;

            if (Directory.Exists(pretrained_model_name_or_path))
            {
                processor_file = Path.Combine(pretrained_model_name_or_path, UtilsInitor.PROCESSOR_NAME);
            }

            var additional_chat_template_files = new Dictionary<string, dynamic>() { };
            var resolved_additional_chat_template_files = new Dictionary<string, dynamic>() { };

            string resolved_chat_template_file = null;
            string resolved_raw_chat_template_file = null;
            string resolved_audio_tokenizer_file = null;
            string resolved_processor_file = null;

            if (File.Exists(pretrained_model_name_or_path))
            {
                resolved_processor_file = pretrained_model_name_or_path;

                // can't load chat-template and audio tokenizer when given a file as pretrained_model_name_or_path
                resolved_chat_template_file = null;
                resolved_raw_chat_template_file = null;
                resolved_audio_tokenizer_file = null;
                is_local = true;
            }
            else
            {
                if (is_local)
                {
                    var template_dir = Path.Combine(pretrained_model_name_or_path, hub.CHAT_TEMPLATE_DIR);

                    if (Directory.Exists(template_dir))
                    {
                        foreach (var template_file in new DirectoryInfo(template_dir).GetFiles("*.jinja"))
                        {
                            var template_name = template_file.Name;

                            additional_chat_template_files[template_name] = $"{hub.CHAT_TEMPLATE_DIR}/{template_file.Name}";
                        }
                    }
                }
                else
                {
                    try
                    {
                        var templates = await hub.list_repo_templates(pretrained_model_name_or_path, local_files_only: local_files_only, revision: revision, cache_dir: cache_dir, token: token);

                        foreach (string template in templates)
                        {
                            var temp = template.EndsWith(".jinja") ? template.Substring(0, template.Length - 6) : template;
                            additional_chat_template_files[temp] = $"{hub.CHAT_TEMPLATE_DIR}/{template}.jinja";
                        }
                    }
                    catch (EntryNotFoundError ex)
                    {
                        // No template dir means no template files
                    }
                }

                processor_file = UtilsInitor.PROCESSOR_NAME;

                try
                {
                    var args = new Dictionary<string, dynamic>()
                                    {
                                        {"cache_dir", cache_dir },
                                        {"force_download", force_download},
                                        {"proxies", proxies},
                                        {"local_files_only", local_files_only},
                                        {"token", token},
                                        {"user_agent", user_agent},
                                        {"revision", revision},
                                        {"subfolder", subfolder},
                                        {"_raise_exceptions_for_missing_entries" , false }
                                    };

                    // Load from local folder or from cache or download from model Hub and cache
                    resolved_processor_file = await hub.cached_file(pretrained_model_name_or_path, processor_file, args.clone());

                    // chat_template.json is a legacy file used by the processor class
                    // a raw chat_template.jinja is preferred in future
                    resolved_chat_template_file = await hub.cached_file(
                                        pretrained_model_name_or_path,
                                        hub.LEGACY_PROCESSOR_CHAT_TEMPLATE_FILE,
                                        args.clone());

                    resolved_raw_chat_template_file = await hub.cached_file(
                        pretrained_model_name_or_path,
                        hub.CHAT_TEMPLATE_FILE,
                        args.clone());

                    var items = resolved_additional_chat_template_files.ToDictionary();

                    resolved_additional_chat_template_files.Clear();

                    foreach (var item in items)
                    {
                        var template_name = item.Key;
                        var template_file = item.Value;

                        resolved_additional_chat_template_files.Add(template_name,
                            await hub.cached_file(pretrained_model_name_or_path, template_file, args.clone())
                            );
                    }

                    resolved_audio_tokenizer_file = await hub.cached_file(
                                                        pretrained_model_name_or_path,
                                                        UtilsInitor.AUDIO_TOKENIZER_NAME,
                                                        args.clone());

                }
                catch (PyException.common.OSError ex)
                {
                    // Raise any environment error raise by `cached_file`. It will have a helpful error message adapted to
                    // the original exception.
                    throw ex;
                }
                catch (Exception ex)
                {
                    // For any other exception, we throw a generic error.
                    throw new OSError($"Can't load processor for '{pretrained_model_name_or_path}'. If you were trying to load" +
                        " it from 'https://huggingface.co/models', make sure you don't have a local directory with the" +
                        $" same name. Otherwise, make sure '{pretrained_model_name_or_path}' is the correct path to a" +
                        $" directory containing a {UtilsInitor.PROCESSOR_NAME} file");
                }
            }

            Dictionary<string, dynamic> chat_templates = null;

            // Add chat template as kwarg before returning because most models don't have processor config
            if (resolved_chat_template_file != null)
            {
                // This is the legacy path
                string content = File.ReadAllText(resolved_chat_template_file, System.Text.Encoding.UTF8);
                var chat_template_json = JsonConvert.DeserializeObject<Dictionary<string, dynamic>>(content);

                chat_templates = new Dictionary<string, dynamic>() { { "default", chat_template_json.GetValueOrDefault("chat_template") } };

                if (resolved_additional_chat_template_files != null && resolved_additional_chat_template_files.Count > 0)
                {
                    throw new Exception("Cannot load chat template due to conflicting files - this checkpoint combines " +
                        "a legacy chat_template.json file with separate template files, which is not " +
                        "supported. To resolve this error, replace the legacy chat_template.json file " +
                        "with a modern chat_template.jinja file.");
                }
            }
            else
            {
                chat_templates = new Dictionary<string, dynamic>();

                foreach (var item in resolved_additional_chat_template_files)
                {
                    var template_name = item.Key;
                    var template_file = item.Value;

                    chat_templates.Add(template_name, FileHelper.ReadFileAsJson(template_file));
                }

                if (resolved_raw_chat_template_file != null)
                {
                    chat_templates["default"] = FileHelper.ReadFileAsJson(resolved_raw_chat_template_file);
                }
            }

            if (chat_templates is Dictionary<string, dynamic> && chat_templates.ContainsKey("default") && chat_templates.Count == 1)
            {
                chat_templates = chat_templates["default"];  // Flatten when we just have a single template/file
            }

            // Existing processors on the Hub created before #27761 being merged don't have `processor_config.json` (if not
            // updated afterward), and we need to keep `from_pretrained` work. So here it fallbacks to the empty dict.
            // (`cached_file` called using `_raise_exceptions_for_missing_entries=False` to avoid exception)
            // However, for models added in the future, we won't get the expected error if this file is missing.
            Dictionary<string, dynamic> processor_dict = null;

            if (resolved_processor_file == null)
            {
                // In any case we need to pass `chat_template` if it is available
                processor_dict = new Dictionary<string, dynamic>();
            }
            else
            {
                try
                {
                    // Load processor dict
                    processor_dict = FileHelper.ReadFileAsJson(resolved_processor_file);
                }
                catch (Exception ex)
                {
                    throw new Exception($"It looks like the config file at '{resolved_processor_file}' is not a valid JSON file.");
                }
            }

            if (is_local)
            {
                LogHelper.LogInfo($"loading configuration file {resolved_processor_file}");
            }
            else
            {
                LogHelper.LogInfo($"loading configuration file {processor_file} from cache at {resolved_processor_file}");
            }

            if (processor_dict.GetValueOrDefault("chat_template") != null)
            {
                LogHelper.LogWarnning("Chat templates should be in a 'chat_template.jinja' file but found key='chat_template' in the processor's config. Make sure to move your template to its own file.");
            }
            else if (chat_templates != null && chat_templates.Count > 0)
            {
                processor_dict["chat_template"] = chat_templates;
            }

            // Audio tokenizer needs to load the model checkpoint first, because the saved
            // json file contains only references to the model path and repo id
            if (resolved_audio_tokenizer_file != null && processor_dict.ContainsKey("audio_tokenizer"))
            {
                Dictionary<string, dynamic> audio_tokenizer_dict = null;

                if (resolved_audio_tokenizer_file != null)
                {
                    audio_tokenizer_dict = FileHelper.ReadFileAsJson(resolved_audio_tokenizer_file);
                }
                else
                {
                    audio_tokenizer_dict = processor_dict["audio_tokenizer"];
                }

                var audio_tokenizer_class = get_possibly_dynamic_module(audio_tokenizer_dict["audio_tokenizer_class"]);
            }

            return (processor_dict, kwargs);
        }

        public static Type get_possibly_dynamic_module(string module_name)
        {
            Assembly assembly = Assembly.GetExecutingAssembly();

            var type = assembly.GetTypes().FirstOrDefault(item => item.Name == module_name);

            if (type != null)
            {
                return type;
            }

            var lookup_locations = new dynamic[] { ////to do
                //transformers_module.IMAGE_PROCESSOR_MAPPING,
                //transformers_module.VIDEO_PROCESSOR_MAPPING,
                tokenization_auto.TOKENIZER_MAPPING,
                feature_extraction_auto.FEATURE_EXTRACTOR_MAPPING,
                //transformers_module.MODEL_FOR_AUDIO_TOKENIZATION_MAPPING
            };

            foreach (var lookup_location in lookup_locations)
            {
                foreach (var custom_class in lookup_location.extra_content.Values)
                {
                    if (ObjectHelper.IsTuple(custom_class)) ////to do
                    {
                        foreach (var custom_subclass in custom_class)
                        {
                            if (custom_subclass != null && custom_subclass.GetType().Name == module_name) ////to do
                            {
                                return custom_subclass;
                            }
                        }
                    }
                    else if (custom_class != null && custom_class.GetType().Name == module_name)
                    {
                        return custom_class;
                    }
                }
            }

            throw new Exception($"Could not find module {module_name} in `transformers`. If this is a custom class, " +
                $"it should be registered using the relevant `AutoClass.register()` function so that " +
                $"other functions can find it!");
        }

        protected static async Task<List<dynamic>> _get_arguments_from_pretrained(Type type, string pretrained_model_name_or_path, Dictionary<string, dynamic> processor_dict = null, Dictionary<string, dynamic> kwargs = null)
        {
            var args = new List<dynamic>();

            processor_dict ??= new Dictionary<string, dynamic>();

            // Remove subfolder from kwargs to avoid duplicate keyword arguments
            string subfolder = kwargs.pop("subfolder", "");

            // get args from processor init signature
            var sub_processors = get_attributes(type);

            kwargs["subfolder"] = subfolder;

            foreach (var sub_processor_type in sub_processors)
            {
                var modality = _get_modality_for_attribute(sub_processor_type);

                var is_primary = sub_processor_type == modality;

                if (sub_processor_type.Contains("tokenizer"))
                {
                    // This is only necessary for the checkpoint in test_processing_mistral3.py which has no config.json and
                    // the tokenizer_config.json references LlamaTokenizerFast. TODO: update the config on the hub.

                    dynamic tokenizer = null;

                    if (type.Name.Contains("PixtralProcessor"))
                    {
                        tokenizer = await new TokenizersBackend(kwargs: kwargs.clone()).from_pretrained(pretrained_model_name_or_path, kwargs: kwargs.clone());
                    }
                    else
                    {
                        tokenizer = await _load_tokenizer_from_pretrained(type, sub_processor_type, pretrained_model_name_or_path, kwargs: kwargs.clone());
                    }

                    args.Add(tokenizer);
                }
                else if (is_primary)
                {
                    // Primary non-tokenizer sub-processor: load via Auto class
                    Type auto_processor_class = ProcessingUtils.MODALITY_TO_AUTOPROCESSOR_MAPPING.get(sub_processor_type);

                    // For backward compatibility, check if sub-processor class name is hardcoded as an attribute of the processor class.
                    var attr = type.GetProperties().FirstOrDefault(item => item.Name == sub_processor_type + "_class"); ////to do

                    if (attr != null)
                    {
                        var sub_processor_class_name = attr.Name;

                        LogHelper.LogWarnning($"`{type.Name}` defines `{sub_processor_type}_class = '{sub_processor_class_name}'`, which is deprecated. Register the correct mapping in `{auto_processor_class}` instead.");

                        auto_processor_class = get_possibly_dynamic_module(sub_processor_class_name);
                    }

                    dynamic sub_processor = null;

                    if (auto_processor_class == typeof(AutoFeatureExtractor))
                    {
                        var result = await AutoFeatureExtractor.from_pretrained(pretrained_model_name_or_path, kwargs: kwargs.clone());

                        if (ObjectHelper.IsTuple(result))
                        {
                            sub_processor = result.Item1;
                        }
                        else
                        {
                            sub_processor = result;
                        }
                    }
                    else
                    {
                        throw new NotImplementedException($"{auto_processor_class.Name} hasn't been implemented yet.");
                    }

                    args.Add(sub_processor);
                }
                else if (processor_dict.ContainsKey(sub_processor_type))
                {
                    // Additional non-tokenizer sub-processor: instantiate from config in processor_dict
                    var sub_processor_config = processor_dict[sub_processor_type];

                    if (sub_processor_config is Dictionary<string, dynamic> dict) ////to do
                    {
                        // Determine the class to instantiate
                        // Image processors have 'image_processor_type', feature extractors have 'feature_extractor_type'
                        var type_key = $"{modality}_type";
                        var class_name = sub_processor_config.get(type_key);

                        if (class_name is null)
                        {
                            throw new Exception($"Cannot instantiate {sub_processor_type}: missing '{type_key}' in config. Config keys: {dict.Keys.ToArray().ToFridenlyString()}");
                        }

                        var processor_class = get_possibly_dynamic_module(class_name);

                        var parameters = processor_class.GetConstructors().FirstOrDefault()?.GetParameters();

                        var invokeArgs = new List<object>();

                        foreach (ParameterInfo parameter in parameters)
                        {
                            invokeArgs.Add(dict.GetValueOrDefault(parameter.Name));
                        }

                        var sub_processor = Activator.CreateInstance(Type.GetType(processor_class), invokeArgs.ToArray());

                        args.Add(sub_processor);
                    }
                    else
                    {
                        throw new Exception($"Expected dict for {sub_processor_type} in processor_config.json, got {sub_processor_config}");
                    }
                }
                else
                {
                    throw new Exception($"Cannot find config for {sub_processor_type} in processor_config.json. Available keys: {processor_dict.Keys.ToArray().ToFridenlyString()}");
                }
            }

            return args;
        }

        public static List<string> get_attributes(System.Type type)
        {
            var attributes = new List<string>();

            var args_in_init = type.GetConstructors().FirstOrDefault()?.GetParameters()?.ToList() ?? new List<ParameterInfo>();

            foreach (var sub_processor_type in args_in_init)
            {
                // don't treat audio_tokenizer as an attribute
                if (sub_processor_type.Name == "audio_tokenizer")
                {
                    continue;
                }

                if (ProcessingUtils.MODALITY_TO_AUTOPROCESSOR_MAPPING.keys.Any(item => sub_processor_type.Name.Contains(item)))
                {
                    attributes.Add(sub_processor_type.Name);
                }
            }

            // Legacy processors may not override `__init__` and instead expose modality
            // attributes via `<attribute>_class`. In that case, `args_in_init` only exposes
            // `*args`/`**kwargs`, so we need to infer the attributes from those class-level
            // hints to keep backward compatibility (e.g. dynamic processors stored on the Hub).

            if (attributes == null || attributes.Count == 0)
            {
                var items = type.GetFields();

                foreach (FieldInfo item in items)
                {
                    if (item.Name == "audio_tokenizer_class" || !item.Name.EndsWith("_class") || item.GetRawConstantValue() == null)
                    {
                        continue;
                    }

                    var inferred_attribute = item.Name.Substring(0, item.Name.Length - "_class".Length);

                    if (inferred_attribute == "audio_tokenizer")
                    {
                        continue;
                    }

                    if (ProcessingUtils.MODALITY_TO_AUTOPROCESSOR_MAPPING.keys.Any(item => inferred_attribute.Contains(item)))
                    {
                        attributes.Add(inferred_attribute); ////to do
                    }
                }
            }

            return attributes;
        }

        private static async Task<dynamic> _load_tokenizer_from_pretrained(Type type, string sub_processor_type, string pretrained_model_name_or_path, string subfolder = "", Dictionary<string, dynamic> kwargs = null)
        {
            kwargs["subfolder"] = subfolder;

            dynamic auto_processor_class = ProcessingUtils.MODALITY_TO_AUTOPROCESSOR_MAPPING.get("tokenizer");

            if (auto_processor_class == null)
            {
                throw new NotSupportedException($"Type {type.Name} is not a auto type.");
            }

            bool is_primary = sub_processor_type == "tokenizer";
            dynamic tokenizer = null;

            if (is_primary)
            {
                // Primary tokenizer: load from root
                tokenizer = await CallAutoClassFromPretrained(auto_processor_class, pretrained_model_name_or_path, kwargs: kwargs.clone());
            }
            else
            {
                // Additional tokenizer: load from subfolder (e.g., "decoder_tokenizer")
                var tokenizer_subfolder = !string.IsNullOrEmpty(subfolder) ? Path.Combine(subfolder, sub_processor_type) : sub_processor_type;

                kwargs["subfolder"] = tokenizer_subfolder;

                try
                {
                    tokenizer = await CallAutoClassFromPretrained(auto_processor_class, pretrained_model_name_or_path, kwargs: kwargs.clone());
                }
                catch (Exception ex)
                {
                    var fallback_folder = string.IsNullOrEmpty(subfolder) ? "the root directory" : $"subfolder `{subfolder}`";

                    LogHelper.LogWarnning($"Could not load tokenizer from subfolder `{tokenizer_subfolder}`. Falling back to loading from {fallback_folder}. This behavior is deprecated and will be removed in a future version.");

                    tokenizer = await CallAutoClassFromPretrained(auto_processor_class, pretrained_model_name_or_path, kwargs: kwargs.clone());
                }
            }

            return tokenizer;
        }

        private static async Task<dynamic> CallAutoClassFromPretrained(Type type, string pretrained_model_name_or_path, Dictionary<string, dynamic> kwargs = null)
        {
            if (type == typeof(AutoTokenizer))
            {
                return await AutoTokenizer.from_pretrained(pretrained_model_name_or_path, inputs: null, kwargs: kwargs);
            }
            else
            {
                throw new NotSupportedException($"{type.Name} is not suppported.");
            }
        }

        /// <summary>
        /// Method to merge dictionaries of kwargs cleanly separated by modality within a Processor instance.
        /// The order of operations is as follows:
        /// 1) kwargs passed as before have highest priority to preserve BC.
        /// ```python
        /// high_priority_kwargs = {"crop_size" = {"height": 222, "width": 222}, "padding" = "max_length"}
        /// processor(..., **high_priority_kwargs)
        /// ```
        /// 2) kwargs passed as modality-specific kwargs have second priority. This is the recommended API.
        /// ```python
        ///  processor(..., text_kwargs={"padding": "max_length"}, images_kwargs={"crop_size": {"height": 222, "width": 222}}})
        ///  ```
        /// 3) kwargs passed during instantiation of a modality processor have fourth priority.
        /// ```python
        /// tokenizer = tokenizer_class(..., {"padding": "max_length"})
        /// image_processor = image_processor_class(...)
        /// processor(tokenizer, image_processor) // will pass max_length unless overridden by kwargs at call
        /// ```
        /// 4) defaults kwargs specified at processor level have lowest priority.
        /// ```python
        /// class MyProcessingKwargs(ProcessingKwargs, CommonKwargs, TextKwargs, ImagesKwargs, total=False):
        ///  _defaults = {
        ///    "text_kwargs": {
        ///          "padding": "max_length",
        ///          "max_length": 64,
        ///          },
        ///         }
        ///      ```
        /// </summary>
        /// <param name="ModelProcessorKwargs">Typed dictionary of kwargs specifically required by the model passed.</param>
        /// <param name="tokenizer_init_kwargs"> Dictionary of per-modality kwargs to be passed to each modality-specific processor.</param>
        /// <param name="kwargs"></param>
        /// <returns>Dictionary of per-modality kwargs to be passed to each modality-specific processor.</returns>
        public Dictionary<string, Dictionary<string, dynamic>> merge_kwargs(ProcessingKwargs ModelProcessorKwargs, Dictionary<string, dynamic> tokenizer_init_kwargs = null, Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            // holding a copy to avoid mutating user-provided arguments
            // Use deepcopy to also copy nested dicts (like videos_kwargs) that will be modified via pop()
            var args = kwargs.clone();

            // Initialize dictionaries
            var output_kwargs = new Dictionary<string, Dictionary<string, dynamic>>
            {
                { "text_kwargs", new Dictionary<string, dynamic>() { } },
                { "images_kwargs", new Dictionary<string, dynamic>() { }  },
                { "audio_kwargs", new Dictionary<string, dynamic>() { } },
                { "videos_kwargs", new Dictionary<string, dynamic>() { }  }
            };

            var default_kwargs = output_kwargs.ToDictionary();

            var map_preprocessor_kwargs = new Dictionary<string, string>()
            {
                { "text_kwargs", "tokenizer" },
                { "images_kwargs", "image_processor" },
                { "audio_kwargs", "feature_extractor" },
                { "videos_kwargs", "video_processor" }
            };

            var possible_modality_keywords = new string[] { "text", "audio", "videos", "images" };

            var used_keys = new List<string>();

            // get defaults from set model processor kwargs if they exist
            foreach (var kv in default_kwargs)
            {
                string modality = kv.Key;

                default_kwargs[modality] = new Dictionary<string, dynamic>();

                // Some preprocessors define a set of accepted "valid_kwargs" (currently only vision).
                // In those cases, we don’t declare a `ModalityKwargs` attribute in the TypedDict.
                // Instead, we dynamically obtain the kwargs from the preprocessor and merge them
                // with the general kwargs set. This ensures consistency between preprocessor and
                // processor classes, and helps prevent accidental mismatches.
                List<string> modality_valid_kwargs = ObjectHelper.GetPropertyObjectPropertyNames(ModelProcessorKwargs, modality);

                if (map_preprocessor_kwargs.ContainsKey(modality))
                {
                    var preprocessor = ObjectHelper.GetPropertyValue(this, map_preprocessor_kwargs[modality], null);

                    var preprocessor_valid_kwargs = preprocessor != null ? (ObjectHelper.GetPropertyValue(preprocessor, "valid_kwargs", null)) : null;

                    modality_valid_kwargs.update(preprocessor_valid_kwargs != null ? ObjectHelper.GetPropertyNames(preprocessor_valid_kwargs) : []);
                }

                // update defaults with arguments from tokenizer init
                foreach (var modality_key in modality_valid_kwargs)
                {
                    // init with tokenizer init kwargs if necessary
                    if (tokenizer_init_kwargs != null && tokenizer_init_kwargs.ContainsKey(modality_key))
                    {
                        var value = ObjectHelper.HasProperty(this.tokenizer, modality_key) ? ObjectHelper.GetPropertyValue(this.tokenizer, modality_key) : tokenizer_init_kwargs[modality_key];

                        default_kwargs[modality][modality_key] = value;
                    }
                }
            }

            // now defaults kwargs are updated with the tokenizers defaults.
            // pass defaults to output dictionary
            output_kwargs.update(default_kwargs);

            // For `common_kwargs` just update all modality-specific kwargs with same key/values
            var common_kwargs = ModelProcessorKwargs.GetValueOrDefault("common_kwargs", new Dictionary<string, dynamic> { }) as Dictionary<string, dynamic>; ////to do
            common_kwargs.update(args.GetValueOrDefault("common_kwargs", new Dictionary<string, dynamic> { }) as Dictionary<string, dynamic>); ////to do

            if (common_kwargs != null)
            {
                foreach (var kwarg in output_kwargs.Values)
                {
                    kwarg.update(common_kwargs);
                }
            }

            // update modality kwargs with passed kwargs
            var non_modality_kwargs = args.Keys.Except(output_kwargs.Keys).ToList();

            foreach (var item in output_kwargs)
            {
                var modality = item.Key;
                var output_kwarg = item.Value;

                var modality_valid_kwargs = ObjectHelper.GetPropertyObjectPropertyNames(ModelProcessorKwargs, modality);

                if (map_preprocessor_kwargs.ContainsKey(modality))
                {
                    var preprocessor = ObjectHelper.GetPropertyValue(this, map_preprocessor_kwargs[modality], null); ////to do

                    var preprocessor_valid_kwargs = preprocessor != null ? ObjectHelper.GetPropertyValue(preprocessor, "valid_kwargs", null) : null;

                    modality_valid_kwargs.update(preprocessor_valid_kwargs != null ? ObjectHelper.GetPropertyNames(preprocessor_valid_kwargs) : []);
                }

                foreach (var modality_key in modality_valid_kwargs)
                {
                    dynamic kwarg_value = null;

                    // check if we received a structured kwarg dict or not to handle it correctly
                    if (args.ContainsKey(modality))
                    {
                        kwarg_value = args[modality].pop(modality_key, "__empty__");

                        // check if this key was passed as a flat kwarg.
                        if (kwarg_value != "__empty__" && non_modality_kwargs.Contains(modality_key))
                        {
                            throw new Exception($"Keyword argument {modality_key} was passed two times:{Environment.NewLine}in a dictionary for {modality} and as a **kwarg.");
                        }

                        // fall back to the flat kwarg when the modality dict is present but doesn't carry this key
                        if (kwarg_value == "__empty__" && non_modality_kwargs.Contains(modality_key))
                        {
                            kwarg_value = args[modality_key];
                        }
                    }
                    else if (args.ContainsKey(modality_key))
                    {
                        // we get a modality_key instead of popping it because modality-specific processors
                        // can have overlapping kwargs
                        kwarg_value = args.GetValueOrDefault(modality_key, "__empty__");
                    }
                    else
                    {
                        kwarg_value = "__empty__";
                    }

                    if (!(kwarg_value is string) || kwarg_value != "__empty__")
                    {
                        output_kwarg[modality_key] = kwarg_value;
                        used_keys.Add(modality_key);
                    }
                }
            }

            // Determine if kwargs is a flat dictionary or contains nested dictionaries
            if (args.Any(t => default_kwargs.ContainsKey(t.Key)))
            {
                // kwargs is dictionary-based, and some keys match modality names
                foreach (var item in args)
                {
                    var modality = item.Key;
                    var subdict = item.Value;

                    if (default_kwargs.ContainsKey(modality))
                    {
                        foreach (var subItem in subdict)
                        {
                            var subkey = subItem.Key;
                            var subvalue = subItem.Value;

                            if (!used_keys.Contains(subkey))
                            {
                                output_kwargs[modality][subkey] = subvalue;
                                used_keys.Add(subkey);
                            }
                        }
                    }
                }
            }
            else
            {
                // kwargs is a flat dictionary
                foreach (var item in args)
                {
                    var key = item.Key;
                    var kwarg = item.Value;

                    if (!used_keys.Contains(key) && !possible_modality_keywords.Contains(key))
                    {
                        LogHelper.LogWarnning($"Keyword argument `{key}` is not a valid argument for this processor and will be ignored.");
                    }
                }
            }

            foreach (var item in ObjectHelper.GetPropertyProperties(ModelProcessorKwargs))
            {
                var key = item.Key;
                var typed_dict_obj = item.Value; ////to do

                if (map_preprocessor_kwargs.ContainsKey(key))
                {
                    var preprocessor = ObjectHelper.GetPropertyValue(this, map_preprocessor_kwargs[key], null);

                    if (preprocessor == null || ObjectHelper.GetPropertyValue(preprocessor, "valid_kwargs", null) == null)
                    {
                        continue;
                    }

                    var preprocessor_typed_dict_obj = ObjectHelper.GetPropertyValue(preprocessor, "valid_kwargs");
                    //typed_dict_obj = _merge_typed_dict(preprocessor_typed_dict_obj, typed_dict_obj); ////to do
                }

                //validate_typed_dict(typed_dict_obj, output_kwargs[key]); ////to do
            }

            return output_kwargs;
        }

        /// <summary>
        /// Replace multimodal placeholder tokens in a batch of text strings with their
        /// expanded representations, and return the modified texts alongside offset metadata.
        /// </summary>
        /// <param name="text"></param>
        /// <param name="images_replacements"></param>
        /// <param name="videos_replacements"></param>
        /// <param name="audio_replacements"></param>
        /// <returns></returns>
        public (List<string>, List<List<Dictionary<string, dynamic>>>) get_text_with_replacements(List<string> text, List<string> images_replacements,
            List<string> videos_replacements, List<string> audio_replacements)
        {
            // Early exit if no special tokens found, nothing to replace or if text is not a list
            if (this.all_special_multimodal_tokens().Count == 0)
            {
                return (text, new List<List<Dictionary<string, dynamic>>>());
            }

            // Use named regex so we can extract groups later and replace
            // TODO @raushan: vllm encodes text and mm-data separately causing errors when a placeholder
            // has no associated mm-data. Thus we can check if there are any `replacements` and skip otherwise
            // Plan: update all models and contrib to vllm, they might benefit largely from `replacement_offsets`
            var token_groups = new List<dynamic>();
            var image_token = this.getattr<string>("image_token", null);
            var video_token = this.getattr<string>("video_token", null);
            var audio_token = this.getattr<string>("audio_token", null);

            if (images_replacements.Count > 0 && image_token is not null)
            {
                token_groups.Add($"(?<image>{Regex.Escape(image_token)})");
            }

            if (videos_replacements.Count > 0 && video_token is not null)
            {
                token_groups.Add($"(?<video>{Regex.Escape(video_token)})");
            }

            if (audio_replacements.Count > 0 && audio_token is not null)
            {
                token_groups.Add($"(?<audio>{Regex.Escape(audio_token)})");
            }

            var regex_special_mm_tokens = string.Join("|", token_groups) ?? @"(?!)";

            var batch_replacement_offsets = new List<List<Dictionary<string, dynamic>>>();

            foreach (var batch_idx in RangeHelper.GetRange(text.Count))
            {
                var last = 0;
                var offset = 0;
                var replacement_offsets = new List<Dictionary<string, dynamic>>();
                var expanded_sample = new List<string>();

                foreach (Match m in Regex.Matches(text[batch_idx], regex_special_mm_tokens))
                {
                    var start = m.Index;
                    var end = m.Index + m.Length;

                    expanded_sample.Add(text[batch_idx].Substring(last, start - last));

                    // adjust spans using running offset if one sample has several MM data associated
                    var start_with_offset = start + offset;

                    var mm_type = m.Groups[m.Groups.Count - 1].Value;

                    string replacement_text = null;

                    if (mm_type == "image")
                    {
                        replacement_text = images_replacements.FirstOrDefault();
                    }
                    else if (mm_type == "video")
                    {
                        replacement_text = videos_replacements.FirstOrDefault();
                    }
                    else if (mm_type == "audio")
                    {
                        replacement_text = audio_replacements.FirstOrDefault();
                    }

                    replacement_offsets.Add(new Dictionary<string, dynamic>()
                    {
                        {"type", mm_type },
                        {"span", (start, end) },
                        {"new_span", (start_with_offset, start_with_offset + replacement_text.Length) },
                        {"text", m.Value }, ////to do
                        { "replacement", replacement_text }
                    }
                    );

                    expanded_sample.Add(replacement_text);

                    // update the offsets and the last position
                    offset += replacement_text.Length - (end - start);
                    last = end;
                }

                expanded_sample.Add(text[batch_idx].Substring(last));
                text[batch_idx] = string.Join("", expanded_sample);
                batch_replacement_offsets.Add(replacement_offsets);
            }

            return (text, batch_replacement_offsets);
        }

        /// <summary>
        /// Build per-token modality type IDs for a batch of token_id sequences.
        /// </summary>
        /// <param name="input_ids"></param>
        /// <returns></returns>
        public List<List<int>> create_mm_token_type_ids(List<dynamic> input_ids)
        {
            var mm_token_type_ids = new List<List<int>>();

            foreach (var tokenizer_input in input_ids)
            {
                var input = tokenizer_input;

                // Convert tensor rows to a list so `np.array` avoids NumPy 2.0's `__array__` copy-keyword deprecation.
                if (!(tokenizer_input is List<int>))
                {
                    input = tokenizer_input.tolist();
                }

                input = np.array(tokenizer_input);

                var mm_token_types = np.zeros_like(tokenizer_input);
                mm_token_types[np.isin(tokenizer_input, this.image_token_ids.ToArray())] = 1;
                mm_token_types[np.isin(tokenizer_input, this.video_token_ids.ToArray())] = 2;
                mm_token_types[np.isin(tokenizer_input, this.audio_token_ids.ToArray())] = 3;

                mm_token_type_ids.Add(mm_token_types.tolist());
            }

            return mm_token_type_ids;
        }

        /// <summary>
        /// Checks that number of special tokens in text and processed text is same. The count can be different
        /// if tokenized text was truncated, leading to issues in model code.
        /// </summary>
        /// <param name="text"></param>
        /// <param name="text_inputs"></param>
        /// <param name="modalities"></param>
        private void _check_special_mm_tokens(List<string> text, BatchFeature text_inputs, List<string> modalities)
        {
            var input_ids = text_inputs["input_ids"];

            if (input_ids.hasattr("tolist")) ////to do
            {
                input_ids = input_ids.tolist();
            }

            foreach (var modality in modalities)
            {
                var token_str = this.getattr<string>($"{modality}_token", null);
                var token_id = this.getattr<int?>($"{modality}_token_id", null);

                if (token_str is not null && token_id is not null)
                {
                    var ids_count = (input_ids as List<List<int>>).Select(item => item.Count(t => t == token_id)).ToList();

                    var text_count = text.Select(item => StringHelper.CountSubstring(item, token_str)).ToList();

                    if (ids_count != text_count)
                    {
                        throw new ValueError($"Mismatch in `{modality}` token count between text and `input_ids`. Got ids={ids_count} and text={text_count}. " +
                            "Likely due to `truncation='max_length'`. Please disable truncation or increase `max_length`.");
                    }
                }
            }

        }

        /// <summary>
        /// This method forwards all its arguments to PreTrainedTokenizer's [`~PreTrainedTokenizer.batch_decode`]. Please
        /// refer to the docstring of this method for more information.
        /// </summary>
        /// <param name="args"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public dynamic batch_decode(List<dynamic> args, Dictionary<string, dynamic> kwargs)
        {
            if (!this.hasattr("tokenizer"))
            {
                throw new ValueError($"Cannot batch decode text: {this.GetName()} has no tokenizer.");
            }

            return this.tokenizer.batch_decode(args, kwargs: kwargs);
        }

        /// <summary>
        /// This method forwards all its arguments to PreTrainedTokenizer's [`~PreTrainedTokenizer.decode`]. Please refer to
        /// the docstring of this method for more information.
        /// </summary>
        /// <param name="args"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public dynamic decode(List<dynamic> args, Dictionary<string, dynamic> kwargs)
        {
            if (!this.hasattr("tokenizer"))
            {
                throw new ValueError($"Cannot decode text: {this.GetType().Name} has no tokenizer.");
            }

            return this.tokenizer.decode(args, kwargs: kwargs);
        }

        public static (Dictionary<string, dynamic>, Dictionary<string, dynamic>) validate_init_kwargs(Dictionary<string, dynamic> processor_config, List<string> valid_kwargs)
        {
            var kwargs_from_config = processor_config.Keys;
            var valid_kwargs_set = valid_kwargs;

            var unused_keys = kwargs_from_config.Except(valid_kwargs_set);
            var valid_keys = kwargs_from_config.Intersect(valid_kwargs_set);

            var unused_kwargs = new Dictionary<string, dynamic>();
            var valid_kwargs_dict = new Dictionary<string, dynamic>();

            foreach (var k in unused_keys)
            {
                unused_kwargs.Add(k, processor_config[k]);
            }

            foreach (var k in valid_keys)
            {
                valid_kwargs_dict.Add(k, processor_config[k]);
            }

            return (unused_kwargs, valid_kwargs_dict);
        }
    }
}
