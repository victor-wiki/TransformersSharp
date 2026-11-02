using TorchSharp;
using static TorchSharp.torch;

namespace TransformersSharp.activations
{
    /// <summary>
    /// Implementation of the GELU activation function currently in Google BERT repo (identical to OpenAI GPT). Also see
    /// the Gaussian Error Linear Units paper: https://huggingface.co/papers/1606.08415
    /// </summary>
    public class NewGELUActivation : nn.Module
    {
        public NewGELUActivation() : base(nameof(NewGELUActivation))
        {

        }

        public Tensor forward(Tensor input)
        {
            return 0.5 * input * (1.0 + torch.tanh(Math.Sqrt(2.0 / Math.PI) * (input + 0.044715 * torch.pow(input, 3.0))));
        }
    }
}
