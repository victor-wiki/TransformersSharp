using TorchSharp;
using static TorchSharp.torch;

namespace TransformersSharp.activations
{
    /// <summary>
    /// Applies GELU approximation that is faster than default and more accurate than QuickGELU. See:
    /// https://github.com/hendrycks/GELUs
    /// 
    /// Implemented along with MEGA (Moving Average Equipped Gated Attention)
    /// </summary>
    public class AccurateGELUActivation : nn.Module
    {
        public float precomputed_constant { get; set; }

        public AccurateGELUActivation() : base(nameof(AccurateGELUActivation))
        {
            this.precomputed_constant = (float)Math.Sqrt(2 / Math.PI);
        }

        public Tensor forward(Tensor input)
        {
            return 0.5 * input * (1 + torch.tanh(this.precomputed_constant * (input + 0.044715 * torch.pow(input, 3))));
        }
    }
}
