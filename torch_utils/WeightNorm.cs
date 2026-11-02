using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.utils;
using static TorchSharp.torch;

namespace TransformersSharp.torch_utils
{
    public class WeightNorm : nn.Module
    {
        public int dim { get; set; }

        public ModuleDict<nn.Module> parametrizations;

        public WeightNorm(int? dim = null) : base(nameof(WeightNorm))
        {
            if (dim is null)
            {
                dim = -1;
            }

            this.dim = dim.Value;
        }

        public Tensor forward(Tensor weight_g, Tensor weight_v)
        {
            //return torch._weight_norm(weight_v, weight_g, this.dim)
            var v = weight_v.contiguous();
            var g = weight_g.contiguous();

            bool can_use_fused = import_utils.is_torch_cuda_available() && (dim == 0 || dim == v.dim() - 1);

            if (can_use_fused)
            {
                //_weight_norm_cuda_interface(v, g, dim); ////to do
            }
            else
            {
                return v * (g / norm_except_dim(v, 2, [0]));
            }

            throw new NotImplementedException();
        }

        public (Tensor, Tensor) right_inverse(Tensor weight)
        {
            var weight_g = norm_except_dim(weight, 2, [0]);
            var weight_v = weight;

            return (weight_g, weight_v);
        }

        public static Tensor norm_except_dim(Tensor v, double pow, long[] dim)
        {
            var reshaped = v.reshape(v.shape[0] * v.shape[1], v.shape[2]);
            var result = torch.linalg.vector_norm(reshaped, pow, [0], false);

            return result.reshape(1, 1, result.shape.LastOrDefault());
        }
    }
}
