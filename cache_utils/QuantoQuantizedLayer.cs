using PyException.common;
using TorchSharp;
using TransformersSharp.utils;

namespace TransformersSharp.cache_utils
{
    public class QuantoQuantizedLayer : QuantizedLayer
    {
        public dynamic qtype { get; set; }
        public dynamic optimizer { get; set; }

        public QuantoQuantizedLayer(int nbits = 4, int axis_key = 0, int axis_value = 0, int q_group_size = 64, int residual_length = 128)
            : base(nbits: nbits, axis_key: axis_key, axis_value: axis_value, q_group_size: q_group_size, residual_length: residual_length)
        {
            // We need to import quanto here to avoid circular imports due to optimum/quanto/models/transformers_models.py
            if (!import_utils.is_optimum_quanto_available())
            {
                throw new ImportError("You need to install optimum-quanto in order to use KV cache quantization with optimum-quanto " +
                                      "backend. Please install it via  with `pip install optimum-quanto`");
            }

            if (!(this.nbits == 2 || this.nbits == 4))
            {
                throw new ValueError($"`nbits` for `quanto` backend has to be one of [`2`, `4`] but got {this.nbits}");
            }

            if (!(this.axis_key == 0 || this.axis_key == -1))
            {
                throw new ValueError($"`axis_key` for `quanto` backend has to be one of [`0`, `-1`] but got {this.axis_key}");
            }

            if(!(this.axis_value == 0 || this.axis_value == -1))
            {
                throw new ValueError($"`axis_value` for `quanto` backend has to be one of [`0`, `-1`] but got {this.axis_value}");
            }

            //this.qtype = this.nbits == 4 ? qint4 : qint2; ////to do
            //this.optimizer = new MaxOptimizer();  // hardcode as it's the only one for per-channel quantization ////to do

        }

        protected override torch.Tensor _dequantize(torch.Tensor q_tensor)
        {
            return q_tensor;// qtensor.dequantize(); ////to do
        }

        protected override torch.Tensor _quantize(torch.Tensor tensor, int axis)
        {
            //var (scale, zeropoint) = this.optimizer(tensor, this.qtype, axis, this.q_group_size);
            //var qtensor = quantize_weight(tensor, this.qtype, axis, scale, zeropoint, this.q_group_size);

            return tensor; // qtensor; ////to do
        }
    }
}
