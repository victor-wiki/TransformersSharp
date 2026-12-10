namespace TransformersSharp.generation.continuous_batching
{
    /// <summary>
    /// Status of a generation request through its lifecycle.
    /// </summary>
    public enum RequestStatus
    {
        PENDING = 0,
        PREFILLING = 1,
        DECODING = 2,
        FINISHED = 3,
        FAILED = 4
    }
}
