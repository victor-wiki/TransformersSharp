using TorchSharp;
using TransformersSharp.configuration_utils;
using TransformersSharp.generation.configuration_utils;
using TransformersSharp.modeling_utils;
using static TorchSharp.torch;

namespace TransformersSharp.typing
{
    public class GenerativePreTrainedModel
    {
        public PreTrainedConfig config { get; set; }  // PretrainedConfig — kept as Any to avoid circular imports
        public PreTrainedModel model { get; set; }
        public torch.Device device { get; set; }
        public ScalarType? dtype { get; set; }
        public string main_input_name { get; set; }
        public string base_model_prefix { get; set; }
        internal bool _is_stateful { get; set; }
        public dynamic hf_quantizer { get; set; }
        public dynamic encoder => this.model.get_encoder();      
        public Dictionary<string, dynamic> hf_device_map { get; set; }
        internal long? _previous_max_cache_length { get; set; }
        public GenerationConfig generation_config { get; set; }

        public virtual bool can_generate() { return false; }

        public virtual bool is_remote_code() { return false; }        
    }
}
