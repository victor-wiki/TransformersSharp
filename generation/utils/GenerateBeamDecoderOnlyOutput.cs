using TorchSharp;
using TransformersSharp.cache_utils;
using TransformersSharp.modeling_outputs;

namespace TransformersSharp.generation.utils
{
    /// <summary>
    /// Outputs of decoder-only generation models, when using beam methods.
    /// </summary>
    public class GenerateBeamDecoderOnlyOutput : ModelOutput
    {
        public torch.Tensor sequences { get; set; }
        public torch.Tensor sequences_scores { get; set; }
        public List<torch.Tensor> scores { get; set; }
        public List<torch.Tensor> logits { get; set; }
        public torch.Tensor beam_indices { get; set; }
        public List<torch.Tensor> attentions { get; set; }
        public List<torch.Tensor> hidden_states { get; set; }
        public Cache past_key_values { get; set; }
    }
}
