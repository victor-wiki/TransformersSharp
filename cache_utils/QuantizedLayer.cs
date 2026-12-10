using TorchSharp;

namespace TransformersSharp.cache_utils
{
    /// <summary>
    /// A quantized layer similar to what is described in the [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache paper](https://huggingface.co/papers/2402.02750).
    /// It allows the model to generate longer sequence length without allocating too much memory for the key and value caches by
    /// applying quantization.
    /// 
    /// The cache has two types of storage, one for original precision and one for the quantized cache.A `residual length`
    /// is set as a maximum capacity for the original precision cache. When the length goes beyond maximum capacity, the original
    /// precision cache is discarded and moved into the quantized cache.The quantization is done per-channel with a set `q_group_size`
    /// for both Keys and Values, in contrast to what was described in the paper.
    /// </summary>
    public abstract class QuantizedLayer : DynamicLayer
    {
        protected torch.Tensor _quantized_keys;
        protected torch.Tensor _quantized_values;

        public int nbits { get; set; }
        public int axis_key { get; set; }
        public int axis_value { get; set; }
        public int q_group_size { get; set; }
        public int residual_length {  get; set; }


        public QuantizedLayer(int nbits = 4, int axis_key = 0, int axis_value = 0, int q_group_size = 64, int residual_length = 128):base()
        {
            this.nbits = nbits;
            this.axis_key = axis_key;
            this.axis_value = axis_value;
            this.q_group_size = q_group_size;
            this.residual_length = residual_length;
            this.cumulative_length = 0;
        }

        public override (torch.Tensor, torch.Tensor) update(torch.Tensor key_states, torch.Tensor value_states, List<dynamic> args = null, Dictionary<string, dynamic> kwargs = null)
        {
            this.cumulative_length += key_states.shape.TakeLast(2).FirstOrDefault();

            // Lazy initialization
            if (!this.is_initialized)
            {
                this.lazy_initialization(key_states, value_states);
                this._quantized_keys = this._quantize(key_states.contiguous(), axis : this.axis_key);
                this._quantized_values = this._quantize(value_states.contiguous(), axis : this.axis_value);

                return (key_states, value_states);
            }

            var dequant_keys = this._dequantize(this._quantized_keys);
            var dequant_values = this._dequantize(this._quantized_values);
            var keys_to_return = torch.cat([dequant_keys, this.keys, key_states], dim: -2);
            var values_to_return = torch.cat([dequant_values, this.values, value_states], dim: -2);

            if(this.keys.dim() == 4 && this.keys.shape.TakeLast(2).FirstOrDefault() + 1 >= this.residual_length)
            {
                this._quantized_keys = this._quantize(keys_to_return.contiguous(), axis: this.axis_key);
                this._quantized_values = this._quantize(values_to_return.contiguous(), axis: this.axis_value);
                this.keys = torch.tensor(new long[] { }, dtype : key_states.dtype, device : key_states.device);
                this.values = torch.tensor(new long[] { }, dtype : key_states.dtype, device : key_states.device);
            }
            else
            {
                this.keys = torch.cat([this.keys, key_states], dim: -2);
                this.values = torch.cat([this.values, value_states], dim: -2);
            }

            return (keys_to_return, values_to_return);
        }

        protected abstract torch.Tensor _quantize(torch.Tensor tensor, int axis);
        protected abstract torch.Tensor _dequantize(torch.Tensor q_tensor);
    }
}
