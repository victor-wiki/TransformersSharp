using TransformersSharp.models.auto;

namespace TransformersSharp.configuration_utils
{
    public class ConfigurationUtils
    {
        private static LazyConfigMapping _CONFIG_MAPPING = null;
        public static LazyConfigMapping CONFIG_MAPPING => _CONFIG_MAPPING;

        static ConfigurationUtils()
        {
            _CONFIG_MAPPING = new LazyConfigMapping(auto_mappings.CONFIG_MAPPING_NAMES);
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

                if (auto_mappings.DEPRECATED_MODELS.Contains(key))
                {
                    key = $"deprecated.{key}";
                }

                return key;
            }

            key = key.Replace("-", "_");

            if (auto_mappings.DEPRECATED_MODELS.Contains(key))
            {
                key = $"deprecated.{key}";
            }

            return key;
        }
    }
}
