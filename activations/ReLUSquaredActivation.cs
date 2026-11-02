using TorchSharp;
using static TorchSharp.torch;

namespace TransformersSharp.activations
{
    /// <summary>
    /// Applies the relu^2 activation introduced in https://huggingface.co/papers/2109.08668
    /// </summary>
    public class ReLUSquaredActivation : nn.Module
    {
        public ReLUSquaredActivation() : base(nameof(ReLUSquaredActivation))
        {

        }

        public Tensor forward(Tensor input)
        {
            var relu_applied = nn.functional.relu(input);
            var squared = torch.square(relu_applied);

            return squared;
        }
    }
}
