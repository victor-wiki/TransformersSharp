using PyException.common;
using SharpUtility.Extension;
using TransformersSharp.Model;

namespace TransformersSharp.quantizers
{
    /// <summary>
    /// The Auto-HF quantization config class that takes care of automatically dispatching to the correct
    /// quantization config given a quantization config stored in a dictionary.
    /// </summary>
    public class AutoQuantizationConfig
    {
        public static dynamic from_dict(dynamic cls, Dictionary<string,dynamic> quantization_config_dict)
        {
            var quant_method = quantization_config_dict.get<string>("quant_method");

            // We need a special care for bnb models to make sure everything is BC ..
            if(quantization_config_dict.get("load_in_8bit", false) || quantization_config_dict.get("load_in_4bit", false))
            {
                var suffix = quantization_config_dict.get("load_in_4bit", false) ?"_4bit" : "_8bit";
                quant_method = QuantizationMethod.BITS_AND_BYTES + suffix;
            }
            else if(quant_method is null)
            {
                throw new ValueError("The model's quantization config from the arguments has no `quant_method` attribute. Make sure that the model has been correctly quantized");
            }

            if(!auto.AUTO_QUANTIZATION_CONFIG_MAPPING.ContainsKey(quant_method))
            {
                throw new ValueError($"Unknown quantization type, got {quant_method} - supported types are:" +
                    $" {auto.AUTO_QUANTIZER_MAPPING.Keys.ToArray().ToFridenlyString()}");
            }

            var target_cls = auto.AUTO_QUANTIZATION_CONFIG_MAPPING[quant_method];

            //return target_cls.from_dict(quantization_config_dict);////to do

            return null;
        }
    }
}
