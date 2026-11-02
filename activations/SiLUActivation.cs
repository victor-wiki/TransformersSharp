using static TorchSharp.torch;

namespace TransformersSharp.activations
{
    /// <summary>
    /// See Gaussian Error Linear Units (Hendrycks et al., https://arxiv.org/abs/1606.08415) where the SiLU (Sigmoid Linear
    /// Unit) was originally introduced and coined, and see Sigmoid - Weighted Linear Units for Neural Network Function
    /// Approximation in Reinforcement Learning(Elfwing et al., https://arxiv.org/abs/1702.03118) and Swish: a Self-Gated
    /// Activation Function (Ramachandran et al., https://arxiv.org/abs/1710.05941v1) where the SiLU was experimented with
    /// later.
    /// </summary>
    public class SiLUActivation : nn.Module
    {
        public SiLUActivation() : base(nameof(SiLUActivation))
        {

        }

        public Tensor forward(Tensor input)
        {
            return nn.functional.silu(input);
        }
    }
}
