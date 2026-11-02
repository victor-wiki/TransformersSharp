using TorchSharp;
using static TorchSharp.torch;

namespace TransformersSharp.activations
{
    /// <summary>
    /// Applies GELU approximation that is fast but somewhat inaccurate. See: https://github.com/hendrycks/GELUs
    /// </summary>
    public class QuickGELUActivation : nn.Module
    {
        public QuickGELUActivation() : base(nameof(QuickGELUActivation))
        {

        }

        public Tensor forward(Tensor input)
        {
            return input * torch.sigmoid(1.702 * input);
        }
    }
}
