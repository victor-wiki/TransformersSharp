using static TorchSharp.torch;

namespace TransformersSharp.modeling_outputs
{
    /// <summary>
    /// Base class for model's outputs, with potential hidden states and attentions.
    /// </summary>
    public class BaseModelOutput : ModelOutput
    {
        public Tensor last_hidden_state { get; set; }
        public List<Tensor> hidden_states { get; set; }
        public List<Tensor> attentions { get; set; }
    }
}
