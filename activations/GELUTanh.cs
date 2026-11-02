using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace TransformersSharp.activations
{
    /// <summary>
    ///  A fast C implementation of the tanh approximation of the GeLU activation function. See
    /// https://huggingface.co/papers/1606.08415.
    ///
    /// This implementation is equivalent to NewGELU and FastGELU but much faster.However, it is not an exact numerical
    /// match due to rounding errors.
    /// </summary>
    public class GELUTanh : nn.Module
    {
        public Func<Tensor, Tensor> act { get; set; }

        public GELUTanh(bool use_gelu_tanh_python = false) : base(nameof(GELUTanh))
        {
            if (use_gelu_tanh_python)
            {
                this.act = this._gelu_tanh_python;
            }
            else
            {
                Func<Tensor, Tensor> gelu = (x) => nn.functional.gelu(x, GELU.Approximate.tanh, false);

                this.act = gelu;
            }
        }

        public Tensor _gelu_tanh_python(Tensor input)
        {
            return input * 0.5 * (1.0 + torch.tanh(Math.Sqrt(2.0 / Math.PI) * (input + 0.044715 * torch.pow(input, 3.0))));
        }

        public Tensor forward(Tensor input)
        {
            return this.act(input);
        }
    }
}
