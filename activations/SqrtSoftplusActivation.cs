using static TorchSharp.torch;

namespace TransformersSharp.activations
{
    /// <summary>
    /// sqrt(softplus(x)) — the router scoring function used by DeepSeek V4.
    /// </summary>
    public class SqrtSoftplusActivation : nn.Module
    {
        public SqrtSoftplusActivation() : base(nameof(SqrtSoftplusActivation))
        {

        }

        public Tensor forward(Tensor input)
        {
            return nn.functional.softplus(input).sqrt();
        }
    }
}
