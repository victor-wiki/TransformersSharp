using PyException.common;
using SharpUtility.Helper;
using TorchSharp;
using TransformersSharp.utils;

namespace TransformersSharp.cache_utils
{
    public class HQQQuantizedLayer : QuantizedLayer
    {
        public dynamic quantizer { get; set; }

        public HQQQuantizedLayer(int nbits = 4, int axis_key = 0, int axis_value = 0, int q_group_size = 64, int residual_length = 128)
            : base(nbits: nbits, axis_key: axis_key, axis_value: axis_value, q_group_size: q_group_size, residual_length: residual_length)
        {
            if (!import_utils.is_hqq_available())
            {
                throw new ImportError("You need to install `HQQ` in order to use KV cache quantization with HQQ backend. " +
                                      "Please install it via  with `pip install hqq`");
            }

            if (!ArrayHelper.GetArray(1, 2, 3, 4, 8).Contains(this.nbits))
            {
                throw new ValueError($"`nbits` for `HQQ` backend has to be one of [`1`, `2`, `3`, `4`, `8`] but got {this.nbits}");
            }

            if (!(this.axis_key == 0 || this.axis_key == 1))
            {
                throw new ValueError($"`axis_key` for `HQQ` backend has to be one of [`0`, `1`] but got {this.axis_key}");
            }

            if(!(this.axis_value == 0 || this.axis_value == 1))
            {
                throw new ValueError($"`axis_value` for `HQQ` backend has to be one of [`0`, `1`] but got {this.axis_value}");
            }

            //this.quantizer = new  HQQQuantizer();
        }

        protected override torch.Tensor _quantize(torch.Tensor tensor, int axis)
        {
            return tensor; ////to do
        }

        protected override torch.Tensor _dequantize(torch.Tensor q_tensor)
        {
            return q_tensor; ////to do
        }
    }
}
