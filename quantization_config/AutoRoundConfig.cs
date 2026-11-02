using SharpUtility.Extension;

namespace TransformersSharp.quantization_config
{
    public class AutoRoundConfig: QuantizationConfigMixin
    {
        public static dynamic from_dict(dynamic cls, Dictionary<string, dynamic> config_dict, bool return_unused_kwargs = false, Dictionary<string, dynamic> kwargs = null)
        {
            var quant_method = config_dict["quant_method"];

            if(!quant_method.ContainsKey("auto-round") && !quant_method.ContainsKey("gptq") && !quant_method.ContainsKey("awq"))
            {
                throw new NotImplementedException("Failed to convert to auto_round format. Only `gptqv1`, `awq`, and `auto-round` formats are supported.");
            }

            if(quant_method.ContainsKey("gptq") && config_dict.ContainsKey("meta"))
            {
                throw new NotImplementedException("Failed to convert gptq format to auto_round format. Only supports `gptqv1`");
            }

            if(quant_method.ContainsKey("awq") && config_dict.get("version", "gemm") != "gemm")
            {
                throw new NotImplementedException("Failed to convert awq format to auto_round format. Only supports awq format with gemm version");
            }

            if(quant_method.ContainsKey("auto-round"))
            {
                config_dict["packing_format"] = $"auto_round:{quant_method}";
            }

            return QuantizationConfigMixin.from_dict(cls, config_dict, return_unused_kwargs: return_unused_kwargs, kwargs: kwargs);
        }
    }
}
