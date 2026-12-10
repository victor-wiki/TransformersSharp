using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;
using TransformersSharp.configuration_utils;

namespace TransformersSharp.cache_utils
{
    /// <summary>
    /// A quantizer cache similar to what is described in the
    /// [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache paper](https://huggingface.co/papers/2402.02750).
    /// It allows the model to generate longer sequence length without allocating too much memory for keys and values
    /// by applying quantization.
    /// The cache has two types of storage, one for original precision and one for the
    /// quantized cache.A `residual length` is set as a maximum capacity for the original precision cache. When the
    /// length goes beyond maximum capacity, the original precision cache is discarded and moved into the quantized cache.
    /// The quantization is done per-channel with a set `q_group_size` for both keys and values, in contrast to what was
    /// described in the paper.
    /// 
    /// See `Cache` for details on common methods that are implemented by all cache classes.
    /// </summary>
    public class QuantizedCache : Cache
    {
        public QuantizedCache(string backend, PreTrainedConfig config, int nbits = 4, int axis_key = 0, int axis_value = 0, int q_group_size = 64, int residual_length = 128)
        {
            Type layer_class = null;

            if (backend == "quanto")
            {
                layer_class = typeof(QuantoQuantizedLayer);
            }
            else if (backend == "hqq")
            {
                layer_class = typeof(HQQQuantizedLayer);
            }
            else
            {
                throw new ValueError($"Unknown quantization backend `{backend}`");
            }

            config = config.get_text_config(decoder: true);
            var (layer_types, _) = cache_utils.Utils.get_layer_types_and_kwargs(config);
            var invalid_layer_types = layer_types.ToHashSet().Except(["full_attention"]);

            if (invalid_layer_types.Count() > 0)
            {
                throw new ValueError("`QuantizedCache` is only supported for models with only full attention layers. We found the following invalid layer " +
                    $"types: {invalid_layer_types.ToFridenlyString()}");
            }

            var layers = RangeHelper.GetRange(config.num_hidden_layers).Select(item => Activator.CreateInstance(layer_class, [nbits, axis_key, axis_value, q_group_size, residual_length]) as dynamic).ToList();

            base.Init(layers: layers);
        }
    }
}
