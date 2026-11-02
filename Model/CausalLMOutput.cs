using TransformersSharp.modeling_outputs;
using static TorchSharp.torch;

namespace TransformersSharp.Model
{
    /// <summary>
    /// Base class for causal language model (or autoregressive) outputs.
    /// </summary>
    public class CausalLMOutput: ModelOutput
    {
        public Tensor loss { get; set; }
        public Tensor logits { get; set; }
        public List<Tensor> hidden_states { get; set; }
        public List<Tensor> attentions { get; set; }
    }
}
