using TorchSharp;
using static TorchSharp.torch;

namespace TransformersSharp.activations
{
    /// <summary>
    /// Applies GELU approximation that is slower than QuickGELU but more accurate. See: https://github.com/hendrycks/GELUs
    /// </summary>
    public class FastGELUActivation : nn.Module
    {
        public FastGELUActivation() : base(nameof(FastGELUActivation))
        {

        }

        public Tensor forward(Tensor input)
        {
            return 0.5 * input * (1.0 + torch.tanh(input * 0.7978845608 * (1.0 + 0.044715 * input * input)));
        }
    }
}
