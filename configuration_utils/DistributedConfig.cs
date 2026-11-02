namespace TransformersSharp.configuration_utils
{
    /// <summary>
    /// Configuration for native distributed inference and training with tensor, pipeline, or FSDP2 parallelism.
    /// </summary>
    public class DistributedConfig
    {
        public int? tp_size { get; set; }
        public dynamic tp_plan { get; set; } = null;
        public bool enable_sequence_parallel { get; set; }
        public bool enable_expert_parallel { get; set; }
        public int? fsdp_size { get; set; }
        public bool fsdp_cpu_offload { get; set; }
        public bool fsdp_mixed_precision { get; set; }
        public int? pp_size { get; set; }
    }
}
