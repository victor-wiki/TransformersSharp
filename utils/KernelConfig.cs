namespace TransformersSharp.utils
{
    /// <summary>
    /// Kernel configuration class. This class is used to configure the kernel mapping for a model.
    /// </summary>
    public class KernelConfig : PushToHubMixin
    {
        public bool use_local_kernel { get; set; }
        public bool inherit_mapping { get; set; }
        public HashSet<string> registered_layer_names { get; set; }
        public Dictionary<string, dynamic> kernel_mapping { get; set; }

        public KernelConfig(Dictionary<string, dynamic> kernel_mapping, bool use_local_kernel = false, bool inherit_mapping = true)
        {
            this.kernel_mapping = kernel_mapping is not null ? kernel_mapping : new Dictionary<string, dynamic>();
            this.registered_layer_names = new HashSet<string>();
            this.use_local_kernel = use_local_kernel;
            this.inherit_mapping = inherit_mapping;
        }
    }
}
