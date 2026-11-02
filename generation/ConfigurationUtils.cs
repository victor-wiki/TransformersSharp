namespace TransformersSharp.generation
{
    public class ConfigurationUtils
    {
        public static readonly string[] METADATA_FIELDS = ["_from_model_config", "_commit_hash", "_original_object_hash", "transformers_version"];
        public static readonly string[] STATIC_CACHE_IMPLEMENTATIONS = ["static", "offloaded_static"];
        public static readonly string[] DYNAMIC_CACHE_IMPLEMENTATIONS = ["dynamic", "offloaded", "quantized"];

        // All the following are redundant and deprecated, but kept for BC
        public static readonly string[] DEPRECATED_STATIC_CACHE_IMPLEMENTATIONS = ["sliding_window", "hybrid", "hybrid_chunked", "offloaded_hybrid","offloaded_hybrid_chunked"];

        public static string[] ALL_STATIC_CACHE_IMPLEMENTATIONS => Enumerable.Concat(STATIC_CACHE_IMPLEMENTATIONS, DEPRECATED_STATIC_CACHE_IMPLEMENTATIONS).ToArray();
        public static string[] ALL_CACHE_IMPLEMENTATIONS => Enumerable.Concat(ALL_STATIC_CACHE_IMPLEMENTATIONS, DYNAMIC_CACHE_IMPLEMENTATIONS).ToArray();


    }
}
