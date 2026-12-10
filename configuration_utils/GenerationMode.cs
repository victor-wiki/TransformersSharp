namespace TransformersSharp.configuration_utils
{
    /// <summary>
    /// Possible generation modes, downstream of the [`~generation.GenerationMixin.generate`] method.
    /// </summary>
    public class GenerationMode
    {
        // Non-beam methods
        public const string CONTRASTIVE_SEARCH = "contrastive_search";
        public const string GREEDY_SEARCH = "greedy_search";
        public const string SAMPLE = "sample";
        public const string ASSISTED_GENERATION = "assisted_generation";
        public const string DOLA_GENERATION = "dola_generation";
        // Beam methods
        public const string BEAM_SEARCH = "beam_search";
        public const string BEAM_SAMPLE = "beam_sample";
        public const string CONSTRAINED_BEAM_SEARCH = "constrained_beam_search";
        public const string GROUP_BEAM_SEARCH = "group_beam_search";
    }
}
