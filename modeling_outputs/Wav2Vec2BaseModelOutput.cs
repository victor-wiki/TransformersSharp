using TorchSharp;

namespace TransformersSharp.modeling_outputs
{
    /// <summary>
    /// Base class for models that have been trained with the Wav2Vec2 loss objective.
    /// </summary>
    public class Wav2Vec2BaseModelOutput : ModelOutput
    {
        public torch.Tensor last_hidden_state { get; set; }
        public torch.Tensor extract_features { get; set; }
        public List<torch.Tensor> hidden_states { get; set; }
        public List<torch.Tensor> attentions { get; set; }
    }
}
