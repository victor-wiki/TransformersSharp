using static TorchSharp.torch;

namespace TransformersSharp.activations
{
    /// <summary>
    /// Applies the linear activation function, i.e. forwarding input directly to output.
    /// </summary>
    public class LinearActivation : nn.Module
    {
        public LinearActivation() : base(nameof(LinearActivation))
        {

        }

        public Tensor forward(Tensor input)
        {
            return input;
        }
    }
}
