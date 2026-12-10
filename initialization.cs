using TorchSharp;

namespace TransformersSharp
{
    public class initialization
    {

        public static torch.Tensor copy_(torch.Tensor tensor, torch.Tensor other)
        {
            if(!tensor.is_hf_initialized)
            {
                using(torch.no_grad())
                {
                    return tensor.copy_(other);
                }
            }

            return tensor;
        }

        public static torch.Tensor constant_(torch.Tensor tensor, float val)
        {
            if (!tensor.is_hf_initialized)
            {
                return torch.nn.init.constant_(tensor, val: val);
            }

            return tensor;
        }
    }
}
