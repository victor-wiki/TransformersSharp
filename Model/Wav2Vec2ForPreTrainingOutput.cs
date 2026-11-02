using TorchSharp;
using TransformersSharp.modeling_outputs;

namespace TransformersSharp.Model
{
    public class Wav2Vec2ForPreTrainingOutput : ModelOutput
    {
        public torch.Tensor loss { get; set; }
        public torch.Tensor projected_states { get; set; }
        public torch.Tensor projected_quantized_states { get; set; }
        public torch.Tensor codevector_perplexity { get; set; }
        public List<torch.Tensor> hidden_states { get; set; }
        public List<torch.Tensor> attentions { get; set; }
        public torch.Tensor contrastive_loss { get; set; }
        public torch.Tensor diversity_loss { get; set; }
    }
}
