using HuggingFaceHubSharp;
using SharpUtility.Extension;
using SharpUtility.Helper;
using TransformersSharp.utils;

namespace TransformersSharp.feature_extraction_utils
{
    /// <summary>
    /// This is a feature extraction mixin used to provide saving/loading functionality for sequential and image feature extractors.
    /// </summary>
    public class FeatureExtractionMixin : PushToHubMixin
    {
        private dynamic _auto_class = null;

        public FeatureExtractionMixin(Dictionary<string, dynamic> kwargs)
        {
            // Pop "processor_class", it should not be saved in feature extractor config
            kwargs.pop("processor_class", null);

            // Additional attributes without default values
            foreach (var kp in kwargs)
            {
                this.ExtraData.Add(kp.Key, kp.Value);
            }
        }

        public static async Task<(FeatureExtractionMixin, Dictionary<string, dynamic>)> from_pretrained(string pretrained_model_name_or_path, string cache_dir = null, bool force_download = false,
            bool local_files_only = false, dynamic token = null, string revision = "main", Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            revision ??= "main";

            kwargs["cache_dir"] = cache_dir;
            kwargs["force_download"] = force_download;
            kwargs["local_files_only"] = local_files_only;
            kwargs["revision"] = revision;

            if (token != null)
            {
                kwargs["token"] = token;
            }

            Type cls = null;
            dynamic feature = null;
            dynamic result = null;

            cls = kwargs.GetValueOrDefault("cls", typeof(FeatureExtractionMixin));

            if (cls == typeof(FeatureExtractionMixin) || cls.IsSubclassOf(typeof(FeatureExtractionMixin)))
            {
                feature = await FeatureExtractionMixin.get_feature_extractor_dict(pretrained_model_name_or_path, kwargs: kwargs.clone());
            }
            else
            {
                throw new NotSupportedException($"{cls.Name} is not supported.");
            }

            var feature_extractor_dict = feature.Item1;
            var args = feature.Item2;

            result = FeatureExtractionMixin.from_dict(feature_extractor_dict, kwargs: kwargs.clone());

            return result;
        }

        /// <summary>
        /// Instantiates a type of [`~feature_extraction_utils.FeatureExtractionMixin`] from a Python dictionary of parameters.
        /// </summary>
        /// <param name="feature_extractor_dict"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public static (FeatureExtractionMixin, Dictionary<string, dynamic>) from_dict(Dictionary<string, dynamic> feature_extractor_dict, Dictionary<string, dynamic> kwargs)
        {
            var return_unused_kwargs = kwargs.pop("return_unused_kwargs", false);

            // Update feature_extractor with kwargs if needed
            var to_remove = new List<string>();

            foreach (var kv in kwargs)
            {
                if (feature_extractor_dict.ContainsKey(kv.Key))
                {
                    feature_extractor_dict[kv.Key] = kv.Value;

                    to_remove.Add(kv.Key);
                }
            }

            foreach (var key in to_remove)
            {
                kwargs.pop(key, null);
            }

            Type cls = kwargs.pop("cls", typeof(FeatureExtractionMixin));

            var parameters = cls.GetConstructors().FirstOrDefault().GetParameters();
            List<object> callingParameters = new List<object>();

            foreach (var parameter in parameters)
            {
                if(parameter.Name!= "kwargs")
                {
                    callingParameters.Add(ValueHelper.GetValue(parameter.DefaultValue));
                }
                else
                {
                    callingParameters.Add(kwargs.clone());
                }
            }

            var feature_extractor = Activator.CreateInstance(cls, callingParameters.ToArray());

            LogHelper.LogInfo($"Feature extractor {feature_extractor}");

            return (feature_extractor as FeatureExtractionMixin, return_unused_kwargs ? kwargs : null);
        }

        /// <summary>
        /// From a `pretrained_model_name_or_path`, resolve to a dictionary of parameters, to be used for instantiating a
        /// feature extractor of type [`~feature_extraction_utils.FeatureExtractionMixin`] using `from_dict`.
        /// </summary>
        /// <param name="pretrained_model_name_or_path"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public static async Task<(Dictionary<string, dynamic>, Dictionary<string, dynamic>)> get_feature_extractor_dict(string pretrained_model_name_or_path, Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            var cache_dir = kwargs.pop("cache_dir", null);
            var force_download = kwargs.pop("force_download", false);
            var proxies = kwargs.pop("proxies", null);
            var subfolder = kwargs.pop("subfolder", null);
            var token = kwargs.pop("token", null);
            var local_files_only = kwargs.pop("local_files_only", false);
            var revision = kwargs.pop("revision", null);

            var from_pipeline = kwargs.pop("_from_pipeline", null);
            var from_auto_class = kwargs.pop("_from_auto", false);

            var user_agent = new Dictionary<string, dynamic>() { { "file_type", "feature extractor" }, { "from_auto_class", from_auto_class } };

            if (from_pipeline is not null)
            {
                user_agent["using_pipeline"] = from_pipeline;
            }

            if (constants.is_offline_mode() && !local_files_only)
            {
                LogHelper.LogInfo("Offline mode: forcing local_files_only=True");
                local_files_only = true;
            }

            bool is_local = Directory.Exists(pretrained_model_name_or_path);
            string feature_extractor_file = null;

            if (Directory.Exists(pretrained_model_name_or_path))
            {
                feature_extractor_file = Path.Combine(pretrained_model_name_or_path, UtilsInitor.FEATURE_EXTRACTOR_NAME);
            }

            var additional_chat_template_files = new Dictionary<string, dynamic>() { };
            var resolved_additional_chat_template_files = new Dictionary<string, dynamic>() { };

            string resolved_feature_extractor_file = null;
            string resolved_processor_file = null;

            if (File.Exists(pretrained_model_name_or_path))
            {
                resolved_feature_extractor_file = pretrained_model_name_or_path;
                resolved_processor_file = null;
                is_local = true;
            }
            else
            {
                feature_extractor_file = UtilsInitor.FEATURE_EXTRACTOR_NAME;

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
                    resolved_processor_file = await hub.cached_file(pretrained_model_name_or_path, filename: UtilsInitor.PROCESSOR_NAME, args.clone());

                    resolved_feature_extractor_file = await hub.cached_file(pretrained_model_name_or_path, filename: feature_extractor_file, args.clone());
                }
                catch (Exception)
                {
                    throw new Exception($"Can't load feature extractor for '{pretrained_model_name_or_path}'. If you were trying to load" +
                        " it from 'https://huggingface.co/models', make sure you don't have a local directory with the" +
                        $" same name. Otherwise, make sure '{pretrained_model_name_or_path}' is the correct path to a" +
                        $" directory containing a {UtilsInitor.FEATURE_EXTRACTOR_NAME} file");
                }
            }

            // Load feature_extractor dict. Priority goes as (nested config if found -> image processor config)
            // We are downloading both configs because almost all models have a `processor_config.json` but
            // not all of these are nested. We need to check if it was saved recently as nested or if it is legacy style
            Dictionary<string, dynamic> feature_extractor_dict = null;
            Dictionary<string, dynamic> processor_dict = null;

            if (resolved_processor_file is not null)
            {
                processor_dict = safe_load_json_file(resolved_processor_file);

                if (processor_dict.ContainsKey("feature_extractor") || processor_dict.ContainsKey("audio_processor"))
                {
                    var defaultValue = processor_dict.GetValueOrDefault("audio_processor") as Dictionary<string, dynamic>;

                    feature_extractor_dict = processor_dict.GetValueOrDefault("feature_extractor", defaultValue);
                }
            }

            if (resolved_feature_extractor_file is not null && feature_extractor_dict is null)
            {
                feature_extractor_dict = safe_load_json_file(resolved_feature_extractor_file);
            }

            if (feature_extractor_dict is null)
            {
                throw new IOException($"Can't load feature extractor for '{pretrained_model_name_or_path}'. If you were trying to load" +
                    " it from 'https://huggingface.co/models', make sure you don't have a local directory with the" +
                    $" same name. Otherwise, make sure '{pretrained_model_name_or_path}' is the correct path to a" +
                    $" directory containing a {feature_extractor_file} file");
            }

            if (is_local)
            {
                LogHelper.LogInfo($"loading configuration file {resolved_feature_extractor_file}");
            }
            else
            {
                LogHelper.LogInfo($"loading configuration file {feature_extractor_file} from cache at {resolved_feature_extractor_file}");
            }

            return (feature_extractor_dict, kwargs.clone());
        }

        /// <summary>
        /// A helper to load safe config files and raise a proper error message if it wasn't serialized correctly
        /// </summary>
        /// <param name="json_file"></param>
        /// <returns></returns>
        public static Dictionary<string, dynamic> safe_load_json_file(string json_file)
        {
            try
            {
                return FileHelper.ReadFileAsJson(json_file);
            }
            catch (Exception ex)
            {
                throw new IOException($"It looks like the config file at '{json_file}' is not a valid JSON file.");
            }
        }
    }
}
