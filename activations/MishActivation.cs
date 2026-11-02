using TorchSharp;
using static TorchSharp.torch;

namespace TransformersSharp.activations
{
    /// <summary>
    /// See Mish: A Self-Regularized Non-Monotonic Activation Function (Misra., https://huggingface.co/papers/1908.08681). Also
    /// visit the official repository for the paper: https://github.com/digantamisra98/Mish
    /// </summary>
    public class MishActivation : nn.Module
    {
        public Func<Tensor, Tensor> act { get; set; }

        public MishActivation() : base(nameof(MishActivation))
        {
            Func<Tensor, Tensor> mish = (x) => nn.functional.mish(x, false);

            this.act = mish;
        }

        private Tensor _mish_python(Tensor input)
        {
            return input * torch.tanh(nn.functional.softplus(input));
        }

        public Tensor forward(Tensor input)
        {
            return this.act(input);
        }
    }
}
