using TorchSharp;
using static TorchSharp.torch;

namespace TransformersSharp.activations
{
    /// <summary>
    /// Applies the xIELU activation function introduced in https://arxiv.org/abs/2411.13010
    /// 
    /// If the user has installed the nickjbrowning/XIELU wheel, we import xIELU CUDA
    /// Otherwise, we emit a single warning and use xIELU Python
    /// </summary>
    public class XIELUActivation : nn.Module
    {
        private float _beta_scalar { get; set; }
        private float _eps_scalar { get; set; }
        private dynamic _xielu_cuda_obj = null;

        public TorchSharp.Modules.Parameter alpha_p;
        public TorchSharp.Modules.Parameter alpha_n;
        public Tensor beta;
        public Tensor eps;
        public bool with_vector_loads { get; set; }


        public XIELUActivation(float alpha_p_init = 0.8f, float alpha_n_init = 0.8f, float beta = 0.5f, double eps = -1e-6,
                               ScalarType? dtype = null, bool with_vector_loads = false) : base(nameof(XIELUActivation))
        {
            dtype ??= torch.bfloat16;

            this.alpha_p = torch.nn.Parameter(torch.log(torch.expm1(torch.tensor(alpha_p_init, dtype: dtype))).unsqueeze(0));
            this.alpha_n = torch.nn.Parameter(torch.log(torch.expm1(torch.tensor(alpha_n_init - beta, dtype: dtype))).unsqueeze(0));
            this.beta = torch.tensor(beta, dtype: dtype);
            this.eps = torch.tensor(eps, dtype: dtype);
            this.with_vector_loads = with_vector_loads;

            // Temporary until xIELU CUDA fully implemented
            this._beta_scalar = (float)beta;
            this._eps_scalar = (float)eps;

            this._xielu_cuda_obj = null;
        }

        public Tensor forward(Tensor input)
        {
            return input; ////to do
        }
    }
}
