using TorchSharp;
using static TorchSharp.torch;

namespace TransformersSharp.activations
{
    /// <summary>
    /// Applies elementwise activation based on Laplace function, introduced in MEGA as an attention activation. See
    /// https://huggingface.co/papers/2209.10655
    /// 
    /// Inspired by squared relu, but with bounded range and gradient for better stability
    /// </summary>
    public class LaplaceActivation : nn.Module
    {
        public LaplaceActivation() : base(nameof(LaplaceActivation))
        {

        }

        public Tensor forward(Tensor input, float mu = 0.707107f, float sigma = 0.282095f)
        {
            input = (input - mu).div(sigma * Math.Sqrt(2.0));

            return 0.5 * (1.0 + torch.erf(input));
        }
    }
}
