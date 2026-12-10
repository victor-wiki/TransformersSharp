namespace TransformersSharp.generation.continuous_batching
{
    /// <summary>
    /// Tracks the current state of a request and the relevant information to update it.
    /// </summary>
    public class FutureRequestState
    {
        // This makes instantiating this class faster
        private string[] __slots__ = ["state", "has_new_token", "complete_blocks", "query_length"];

        public RequestState state { get; set; }
        public bool has_new_token { get; set; }
        public int complete_blocks { get; set; }
        public int query_length { get; set; }

        public FutureRequestState(RequestState state, bool has_new_token, int complete_blocks, int query_length)
        {
            this.state = state;
            this.has_new_token = has_new_token;
            this.complete_blocks = complete_blocks;
            this.query_length = query_length;
        }
    }
}
