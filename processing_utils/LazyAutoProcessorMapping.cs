namespace TransformersSharp.processing_utils
{
    public class LazyAutoProcessorMapping
    {
        private static readonly string baseNamespace = Initor.ROOT_NAMESPACE;

        private static readonly Dictionary<string, (string, string)> _MAPPING_NAMES = new Dictionary<string, (string, string)>()
        {
            {"image_processor", ($"{baseNamespace}.models.auto", "AutoImageProcessor")},
            {"video_processor", ($"{baseNamespace}.models.auto", "AutoVideoProcessor") },
            {"feature_extractor", ($"{baseNamespace}.models.auto", "AutoFeatureExtractor") },
            {"audio_processor", ($"{baseNamespace}.models.auto", "AutoFeatureExtractor")},
            {"tokenizer", ($"{baseNamespace}.models.auto", "AutoTokenizer") }
        };

        public string[] keys => _MAPPING_NAMES.Keys.ToArray();

        public Type get(string key)
        {
            if (!_MAPPING_NAMES.ContainsKey(key))
            {
                throw new Exception($"Not found key:{key}");
            }

            var (module_name, attr_name) = _MAPPING_NAMES[key];

            string className = $"{module_name}.{attr_name}";

            return Type.GetType(className);
        }

        public bool ContainsKey(string key)
        {
            return keys.Contains(key);
        }
    }
}
