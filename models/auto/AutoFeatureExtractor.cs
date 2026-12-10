using SharpUtility.Extension;
using SharpUtility.Helper;
using TransformersSharp.configuration_utils;
using TransformersSharp.Extension;
using TransformersSharp.feature_extraction_utils;
using TransformersSharp.utils;

namespace TransformersSharp.models.auto
{
    /// <summary>
    /// This is a generic feature extractor class that will be instantiated as one of the feature extractor classes of the
    /// library when created with the [`AutoFeatureExtractor.from_pretrained`] class method.
    /// </summary>
    public class AutoFeatureExtractor
    {
        /// <summary>
        /// Instantiate one of the feature extractor classes of the library from a pretrained model vocabulary.
        /// 
        /// The feature extractor class to instantiate is selected based on the `model_type` property of the config object
        /// (either passed as an argument or loaded from `pretrained_model_name_or_path` if possible), or when it's
        /// missing, by falling back to using pattern matching on `pretrained_model_name_or_path`:
        /// </summary>
        /// <param name="pretrained_model_name_or_path"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public static async Task<dynamic> from_pretrained(string pretrained_model_name_or_path, Dictionary<string, dynamic> kwargs = null)
        {
            object config = kwargs.pop("config", null);
            var trust_remote_code = kwargs.pop("trust_remote_code", null);

            kwargs["_from_auto"] = true;

            var (config_dict, _) = await FeatureExtractionMixin.get_feature_extractor_dict(pretrained_model_name_or_path, kwargs.clone());

            dynamic feature_extractor_class = config_dict.GetValueOrDefault("feature_extractor_type", null);
            dynamic feature_extractor_auto_map = null;

            if (config_dict.GetValueOrDefault("auto_map", new Dictionary<string, dynamic>()).ContainsKey("AutoFeatureExtractor"))
            {
                feature_extractor_auto_map = config_dict["auto_map"]["AutoFeatureExtractor"];
            }

            // If we don't find the feature extractor class in the feature extractor config, let's try the model config.
            if (feature_extractor_class is null && feature_extractor_auto_map is null)
            {
                if (!(config is PreTrainedConfig))
                {
                    kwargs.Add("trust_remote_code", trust_remote_code);

                    var result = await AutoConfig.from_pretrained(pretrained_model_name_or_path, kwargs.clone());

                    config = ObjectHelper.IsTuple(result) ? result.Item1 : result;
                }

                // It could be in `config.feature_extractor_type``
                feature_extractor_class = config.getattr<object>("feature_extractor_type", null);

                if (config.hasattr("auto_map") && config.getattr<Dictionary<string, dynamic>>("auto_map")?.ContainsKey("AutoFeatureExtractor")==true)
                {
                    feature_extractor_auto_map = config.getattr<Dictionary<string, dynamic>>("auto_map")["AutoFeatureExtractor"];
                }
            }

            if (feature_extractor_class is not null)
            {
                feature_extractor_class = feature_extraction_auto.feature_extractor_class_from_name(feature_extractor_class);
            }

            string configTypeName = config?.GetType()?.Name;

            var has_remote_code = feature_extractor_auto_map is not null;
            var has_local_code = feature_extractor_class is not null || (configTypeName is not null && feature_extraction_auto.FEATURE_EXTRACTOR_MAPPING.contains(configTypeName));

            var explicit_local_code = has_local_code && !((feature_extractor_class ?? feature_extraction_auto.FEATURE_EXTRACTOR_MAPPING.getitem(configTypeName))?.FullName?.StartsWith(Initor.ROOT_NAMESPACE) == true);

            string upstream_repo = null;

            if (has_remote_code)
            {
                if (feature_extractor_auto_map.Contains("--")) ////to do
                {
                    upstream_repo = feature_extractor_auto_map.Split("--")[0];
                }
                else
                {
                    upstream_repo = null;
                }

                trust_remote_code = dynamic_module_utils.resolve_trust_remote_code(trust_remote_code, pretrained_model_name_or_path, has_local_code, has_remote_code, upstream_repo);
            }

            Func<Type, Task<(FeatureExtractionMixin, Dictionary<string, dynamic>)>> getResult = async (type) =>
            {
                kwargs["cls"] = type;

                if (type.IsSubclassOf(typeof(FeatureExtractionMixin)))
                {
                    var result = await FeatureExtractionMixin.from_pretrained(pretrained_model_name_or_path: pretrained_model_name_or_path, kwargs: kwargs.clone());

                    return result;
                }

                return (null, kwargs);
            };

            if (has_remote_code && trust_remote_code && !explicit_local_code) ////to do
            {
                //feature_extractor_class = dynamic_module_utils.get_class_from_dynamic_module(feature_extractor_auto_map, pretrained_model_name_or_path, kwargs: kwargs.clone());

                //var _ = kwargs.pop("code_revision", null);

                //feature_extractor_class.register_for_auto_class();

                //return feature_extractor_class.from_pretrained(pretrained_model_name_or_path, kwargs.clone());
            }
            else if (feature_extractor_class is not null)
            {
                return await getResult(feature_extractor_class);
            }
            // Last try: we use the FEATURE_EXTRACTOR_MAPPING.
            else if (feature_extraction_auto.FEATURE_EXTRACTOR_MAPPING.contains(configTypeName))
            {
                var feature_extractor_type = feature_extraction_auto.FEATURE_EXTRACTOR_MAPPING.getitem(configTypeName);

                return await getResult(feature_extractor_type);
            }

            throw new NotSupportedException($"Unrecognized feature extractor in {pretrained_model_name_or_path}. Should have a " +
                $"`feature_extractor_type` key in its {UtilsInitor.FEATURE_EXTRACTOR_NAME} of {UtilsInitor.CONFIG_NAME}, or one of the following " +
                $"`model_type` keys in its {UtilsInitor.CONFIG_NAME}: {string.Join(", ", auto_mappings.FEATURE_EXTRACTOR_MAPPING_NAMES.Keys.ToFridenlyString())}");
        }
    }
}
