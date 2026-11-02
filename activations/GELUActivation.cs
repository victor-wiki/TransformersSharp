using TorchSharp;
using static TorchSharp.torch;

namespace TransformersSharp.activations
{
    /// <summary>
    /// Original Implementation of the GELU activation function in Google BERT repo when initially created. For
    /// information: OpenAI GPT's GELU is slightly different (and gives slightly different results): 0.5 * x * (1 +
    /// torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3)))) This is now written in C in nn.functional
    /// Also see the Gaussian Error Linear Units paper: https://huggingface.co/papers/1606.08415
    /// </summary>
    public class GELUActivation : nn.Module
    {
        public Func<Tensor, Tensor> act { get; set; }

        public GELUActivation(bool use_gelu_python = false) : base(nameof(GELUActivation))
        {
            if (use_gelu_python)
            {
                this.act = this._gelu_python;
            }
            else
            {
                this.act = nn.functional.gelu;
            }
        }

        private Tensor _gelu_python(Tensor input)
        {
            return input * 0.5 * (1.0 + torch.erf(input / Math.Sqrt(2.0)));
        }

        public Tensor forward(Tensor input)
        {
            return this.act(input);
        }
    }
}
