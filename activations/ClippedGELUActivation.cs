using PyException.common;
using TorchSharp;
using static TorchSharp.torch;

namespace TransformersSharp.activations
{
    /// <summary>
    /// Clip the range of possible GeLU outputs between [min, max]. This is especially useful for quantization purpose, as
    /// it allows mapping negatives values in the GeLU spectrum.For more information on this trick, please refer to
    /// https://huggingface.co/papers/2004.09602.
    /// 
    /// Gaussian Error Linear Unit. Original Implementation of the gelu activation function in Google Bert repo when
    /// initially created.
    /// 
    /// For information: OpenAI GPT's gelu is slightly different (and gives slightly different results): 0.5 * x * (1 +
    /// torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3)))). See https://huggingface.co/papers/1606.08415
    /// </summary>
    public class ClippedGELUActivation : nn.Module
    {
        public float min { get; set; }
        public float max { get; set; }

        public ClippedGELUActivation(float min, float max) : base(nameof(ClippedGELUActivation))
        {
            if (min > max)
            {
                throw new ValueError($"min should be < max (got min: {min}, max: {max})");
            }

            this.min = min;
            this.max = max;
        }

        public Tensor forward(Tensor input)
        {
            return torch.clip(ActivationGlobal.get_activation("gelu").forward(input), this.min, this.max);
        }
    }
}
