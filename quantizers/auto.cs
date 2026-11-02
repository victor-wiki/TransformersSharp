using PyException.common;
using TransformersSharp.configuration_utils;
using TransformersSharp.Extension;
using TransformersSharp.Model;
using TransformersSharp.quantization_config;

namespace TransformersSharp.quantizers
{
    public class auto
    {
        public static readonly Dictionary<string, string> AUTO_QUANTIZATION_CONFIG_MAPPING = new Dictionary<string, string>()
       {
            {"gguf", "GgufConfig"},
            {"awq", "AwqConfig"},
            {"bitsandbytes_4bit", "BitsAndBytesConfig"},
            {"bitsandbytes_8bit", "BitsAndBytesConfig"},
            {"eetq", "EetqConfig"},
            {"gptq", "GPTQConfig"},
            {"aqlm", "AqlmConfig"},
            {"quanto", "QuantoConfig"},
            {"quark", "QuarkConfig"},
            {"fouroversix", "FourOverSixConfig"},
            {"fp_quant", "FPQuantConfig"},
            {"hqq", "HqqConfig"},
            {"compressed-tensors", "CompressedTensorsConfig"},
            {"fbgemm_fp8", "FbgemmFp8Config"},
            {"higgs", "HiggsConfig"},
            {"torchao", "TorchAoConfig"},
            {"bitnet", "BitNetQuantConfig"},
            {"vptq", "VptqConfig"},
            {"spqr", "SpQRConfig"},
            {"fp8", "FineGrainedFP8Config"},
            {"nvfp4", "NVFP4Config"},
            {"mxfp8", "FineGrainedFP8Config"},
            {"auto-round", "AutoRoundConfig"},
            {"mxfp4", "Mxfp4Config"},
            {"metal", "MetalConfig"},
            {"sinq", "SinqConfig"},
            {"gemma", "GemmaQuantizationConfig"}
        };

        public static readonly Dictionary<string, string> AUTO_QUANTIZER_MAPPING = new Dictionary<string, string>()
        {
            {"awq", "AwqQuantizer"},
            {"bitsandbytes_4bit", "Bnb4BitHfQuantizer"},
            {"bitsandbytes_8bit", "Bnb8BitHfQuantizer"},
            {"gptq", "GptqHfQuantizer"},
            {"aqlm", "AqlmHfQuantizer"},
            {"quanto", "QuantoHfQuantizer"},
            {"quark", "QuarkHfQuantizer"},
            {"fouroversix", "FourOverSixHfQuantizer"},
            {"fp_quant", "FPQuantHfQuantizer"},
            {"eetq", "EetqHfQuantizer"},
            {"higgs", "HiggsHfQuantizer"},
            {"hqq", "HqqHfQuantizer"},
            {"compressed-tensors", "CompressedTensorsHfQuantizer"},
            {"fbgemm_fp8", "FbgemmFp8HfQuantizer"},
            {"torchao", "TorchAoHfQuantizer"},
            {"bitnet", "BitNetHfQuantizer"},
            {"vptq", "VptqHfQuantizer"},
            {"spqr", "SpQRHfQuantizer"},
            {"fp8", "FineGrainedFP8HfQuantizer"},
            {"gguf", "GgufHfQuantizer"},
            {"nvfp4", "NVFP4HfQuantizer"},
            // MXFP8 = FP8 (E4M3 weights) with per-block ``[1}, 32]`` E8M0 (uint8) scales —
            // reuses the FineGrainedFP8 dequant path}, with the E8M0 byte→exponent
            // unpacking handled inside ``Fp8Dequantize._dequantize_one``.
            {"mxfp8", "FineGrainedFP8HfQuantizer"},
            {"auto-round", "AutoRoundQuantizer"},
            {"mxfp4", "Mxfp4HfQuantizer"},
            {"metal", "MetalHfQuantizer"},
            {"sinq", "SinqHfQuantizer"},
            {"gemma", "GemmaQuantizer"},
        };

        public static readonly string[] LOADING_ATTRIBUTES_CONFIG_TYPES = [
                                            "GPTQConfig",
                                            "AwqConfig",
                                            "AutoRoundConfig",
                                            "FbgemmFp8Config",
                                            "CompressedTensorsConfig",
                                            "Mxfp4Config",
                                            "MetalConfig",
                                            "FineGrainedFP8Config"
                                        ];

        public static (HfQuantizer, dynamic, dynamic) get_hf_quantizer(dynamic config, dynamic quantization_config,
               Dictionary<string, dynamic> device_map, bool weights_only, Dictionary<string, dynamic> user_agent, dynamic gguf_file = null)
        {
            if (gguf_file is not null)
            {
                ////to do
            }
            else if (quantization_config is GgufConfig)
            {
                throw new ValueError("Loading a GGUF checkpoint needs the file named as `from_pretrained(..., gguf_file=...)`. " +
                    "`GgufConfig` carries the loading options and does not have to repeat it.");
            }

            var quantization_params_from_config = (config as PreTrainedConfig).getattr<dynamic>("quantization_config") ??
                (config as PreTrainedConfig).get_text_config(decoder: true).getattr<dynamic>("quantization_config", null);

            var pre_quantized = quantization_params_from_config is not null;

            if (pre_quantized && !AutoHfQuantizer.supports_quant_method(quantization_params_from_config))
            {
                pre_quantized = false;
            }

            HfQuantizer hf_quantizer = null;

            if (pre_quantized || quantization_config is not null)
            {
                if (pre_quantized)
                {
                    config.quantization_config = AutoHfQuantizer.merge_quantization_configs(typeof(AutoHfQuantizer), quantization_params_from_config, quantization_config);
                }
                else
                {
                    config.quantization_config = quantization_config;
                }

                hf_quantizer = AutoHfQuantizer.from_config(typeof(AutoHfQuantizer), config.quantization_config, kwargs: new Dictionary<string, dynamic>() { { "pre_quantized", pre_quantized } });
            }
            else
            {
                hf_quantizer = null;
            }

            if (hf_quantizer is not null)
            {
                if (gguf_file is not null && hf_quantizer.quantization_config.quant_method != QuantizationMethod.GGUF)
                {
                    throw new ValueError("You cannot combine Quantization and loading a model from a GGUF file, try again by making sure " +
                        "you did not passed a `quantization_config` or that you did not load a quantized model from the Hub.");
                }

                hf_quantizer.validate_environment(kwargs: new Dictionary<string, dynamic>() { { "device_map", device_map }, { "weights_only", weights_only } });

                device_map = hf_quantizer.update_device_map(device_map);
                config = hf_quantizer.update_tp_plan(config);
                config = hf_quantizer.update_ep_plan(config);

                // In order to ensure popular quantization methods are supported. Can be disable with `disable_telemetry`
                if (!hf_quantizer.quantization_config.getattr("dequantize", false))
                {
                    var quant_method = hf_quantizer.quantization_config.quant_method;
                    user_agent["quant"] = quant_method.getattr("value", quant_method);
                }
            }

            return (hf_quantizer, config, device_map);
        }
    }
}
