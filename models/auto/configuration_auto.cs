namespace TransformersSharp.models.auto
{
    public class configuration_auto
    {
        /// <summary>
        /// Converts a config class name to the corresponding model type
        /// </summary>
        /// <param name="config"></param>
        /// <returns></returns>
        public static string config_class_to_model_type(dynamic config)
        {
            foreach (var (key, cls) in auto_mappings.CONFIG_MAPPING_NAMES)
            {
                if (cls == config)
                {
                    return key;
                }
            }

            // if key not found check in extra content
            foreach (var item in feature_extraction_auto.FEATURE_EXTRACTOR_MAPPING.extra_content)
            {
                var key = item.Key;
                var cls = item.Value;

                if (cls/*.__name__*/ == config) ////to do
                {
                    return key;
                }
            }

            return null;
        }

        /// <summary>
        /// Converts a config key to the corresponding module.
        /// </summary>
        /// <param name="key"></param>
        /// <returns></returns>
        public static string model_type_to_module_name(string key)
        {
            // Special treatment
            if (auto_mappings.SPECIAL_MODEL_TYPE_TO_MODULE_NAME.ContainsKey(key))
            {
                key = auto_mappings.SPECIAL_MODEL_TYPE_TO_MODULE_NAME[key];
            }

            key = key.Replace("-", "_");

            return key;
        }
    }
}
