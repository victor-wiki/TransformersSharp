using TorchSharp;
using TransformersSharp.core_model_loading;
using TransformersSharp.quantizers;

namespace TransformersSharp.Model
{
    /// <summary>
    /// Config for loading weights. This allows bundling arguments that are just
    /// passed around.
    /// </summary>
    public class LoadStateDictConfig
    {
        public string pretrained_model_name_or_path { get; set; }
        public Dictionary<string, dynamic> download_kwargs { get; set; }
        public bool? use_safetensors { get; set; }
        public bool ignore_mismatched_sizes { get; set; }
        public Dictionary<string, dynamic> sharded_metadata { get; set; }
        public Dictionary<string, dynamic> device_map { get; set; }
        public string disk_offload_folder { get; set; }
        public bool offload_buffers { get; set; }
        public TorchSharp.torch.ScalarType? dtype { get; set; }
        public Dictionary<HashSet<string>, torch.ScalarType> dtype_plan { get; set; }
        public HfQuantizer hf_quantizer { get; set; }
        public dynamic device_mesh { get; set; }
        public bool weights_only { get; set; } = true;
        public List<WeightTransform> weight_mapping { get; set; }
        public bool? disable_mmap { get; set; }

        public bool is_quantized => this.hf_quantizer is not null;
    }
}
