using TorchSharp;
using TransformersSharp.configuration_utils;
using TransformersSharp.generation.configuration_utils;
using TransformersSharp.generation.logits_process;
using static TorchSharp.torch;

namespace TransformersSharp.generation.continuous_batching
{
    public abstract class ProtoPretrainedModel: nn.Module
    {
        public PreTrainedConfig config { get; set; }
        public ScalarType dtype { get; set; }
        public torch.Device device { get; set; }

        public ProtoPretrainedModel() : base(nameof(ProtoPretrainedModel)) { }

        public abstract void set_attn_implementation(string attn_implementation);

        public abstract LogitsProcessorList _get_logits_processor(GenerationConfig generation_config);
    }
}
