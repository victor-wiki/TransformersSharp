namespace TransformersSharp.Model
{
    /// <summary>
    /// Possible values for the `truncation` argument in [`PreTrainedTokenizerBase.__call__`]. Useful for tab-completion in
    /// an IDE.
    /// </summary>
    public class TruncationStrategy
    {
        public const string ONLY_FIRST = "only_first";
        public const string ONLY_SECOND = "only_second";
        public const string LONGEST_FIRST = "longest_first";
        public const string DO_NOT_TRUNCATE = "do_not_truncate";
    }
}
