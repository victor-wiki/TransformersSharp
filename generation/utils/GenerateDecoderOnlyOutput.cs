using TorchSharp;
using TransformersSharp.cache_utils;
using TransformersSharp.modeling_outputs;

namespace TransformersSharp.generation.utils
{
    /// <summary>
    /// Outputs of decoder-only generation models, when using non-beam methods.
    /// </summary>
    public class GenerateDecoderOnlyOutput: ModelOutput
    {
        public torch.Tensor sequences { get; set; }
        public List<torch.Tensor> scores { get; set; }
        public List<torch.Tensor> logits { get; set; }
        public List<torch.Tensor> attentions { get; set; }
        public List<torch.Tensor>hidden_states { get; set; }
        public Cache past_key_values { get; set; }
    }
}
