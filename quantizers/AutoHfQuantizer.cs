using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;
using TransformersSharp.Model;
using TransformersSharp.quantization_config;

namespace TransformersSharp.quantizers
{
    /// <summary>
    /// The Auto-HF quantizer class that takes care of automatically instantiating to the correct
    /// `HfQuantizer` given the `QuantizationConfig`.
    /// </summary>
    public class AutoHfQuantizer
    {
        public static bool supports_quant_method(Dictionary<string, dynamic> quantization_config_dict)
        {
            var quant_method = quantization_config_dict.get<string>("quant_method", null);

            if (quantization_config_dict.get("load_in_8bit", false) || quantization_config_dict.get("load_in_4bit", false))
            {
                var suffix = quantization_config_dict.get("load_in_4bit", false) ? "_4bit" : "_8bit";

                quant_method = QuantizationMethod.BITS_AND_BYTES + suffix;
            }
            else if (quant_method is null)
            {
                throw new ValueError("The model's quantization config from the arguments has no `quant_method` attribute. Make sure that the model has been correctly quantized");
            }

            if (auto.AUTO_QUANTIZATION_CONFIG_MAPPING.ContainsKey(quant_method))
            {
                LogHelper.LogWarnning($"Unknown quantization type, got {quant_method} - supported types are:" +
                    $" {auto.AUTO_QUANTIZER_MAPPING.Keys.ToArray().ToFridenlyString()}. Hence, we will skip the quantization. " +
                    "To remove the warning, you can delete the quantization_config attribute in config.json");

                return false;
            }

            return true;
        }

        /// <summary>
        /// handles situations where both quantization_config from args and quantization_config from model config are present.
        /// </summary>
        /// <param name="cls"></param>
        /// <param name="quantization_config"></param>
        /// <param name="quantization_config_from_args"></param>
        /// <returns></returns>
        public static dynamic merge_quantization_configs(Type cls, dynamic quantization_config, QuantizationConfigMixin quantization_config_from_args)
        {
            string warning_msg = null;

            if (quantization_config_from_args is not null)
            {
                warning_msg = "You passed `quantization_config` or equivalent parameters to `from_pretrained` but the model you're loading" +
                     " already has a `quantization_config` attribute. The `quantization_config` from the model will be used.";
            }
            else
            {
                warning_msg = "";
            }

            if (ObjectHelper.IsDictionary(quantization_config))
            {
                // Convert the config based on the type of quantization_config_from_args (e.g., AutoRoundConfig), which takes priority before automatic configuration dispatch.
                if (quantization_config_from_args is AutoRoundConfig)
                {
                    quantization_config = AutoRoundConfig.from_dict(cls, quantization_config).Item1;
                }
                else
                {
                    quantization_config = AutoQuantizationConfig.from_dict(cls, quantization_config);
                }
            }

            if (quantization_config_from_args is not null && quantization_config.GetType().Name != quantization_config_from_args.GetType().Name)
            {
                throw new ValueError($"The model is quantized with {quantization_config.GetType().Name} but you are passing a {quantization_config_from_args.GetType().Name} config. " +
                    "Please make sure to pass the same quantization config class to `from_pretrained` with different loading attributes.");
            }

            if (auto.LOADING_ATTRIBUTES_CONFIG_TYPES.Contains(quantization_config.GetType().Name as string) && auto.LOADING_ATTRIBUTES_CONFIG_TYPES.Contains(quantization_config_from_args.GetType().Name))
            {
                var loading_attr_dict = quantization_config_from_args.get_loading_attributes();

                foreach (var (attr, val) in loading_attr_dict)
                {
                    quantization_config.setattr(attr, val);
                }

                if (loading_attr_dict.Count > 0)
                {
                    warning_msg += $"However, loading attributes (e.g. {loading_attr_dict.Keys.ToArray().ToFridenlyString()}) will be overwritten with the one you passed to `from_pretrained`. The rest will be ignored.";
                }
            }

            if (warning_msg != "" && ArrayHelper.GetArray("Mxfp4Config", "MetalConfig", "FineGrainedFP8Config").Contains(quantization_config.GetType().Name as string))
            {
                ConsoleHelper.Warn(warning_msg);
            }
            else
            {
                // in the case of mxfp4, we don't want to print the warning message, bit confusing for users
                LogHelper.LogInfo(warning_msg);
            }

            return quantization_config;
        }

        public static dynamic from_config(Type cls, dynamic quantization_config, Dictionary<string, dynamic> kwargs)
        {
            // Convert it to a QuantizationConfig if the q_config is a dict
            if (ObjectHelper.IsDictionary(quantization_config))
            {
                quantization_config = AutoQuantizationConfig.from_dict(cls, quantization_config);
            }

            var quant_method = quantization_config.quant_method;

            // Again, we need a special care for bnb as we have a single quantization config
            // class for both 4-bit and 8-bit quantization
            if (quant_method == QuantizationMethod.BITS_AND_BYTES)
            {
                if (!(quantization_config is BitsAndBytesConfig))
                {
                    throw new TypeError("Found `quant_method=bitsandbytes` but `quantization_config` is not a `BitsAndBytesConfig`.");
                }

                if (quantization_config.load_in_8bit)
                {
                    quant_method += "_8bit";
                }
                else
                {
                    quant_method += "_4bit";
                }
            }

            if (!auto.AUTO_QUANTIZER_MAPPING.ContainsKey(quant_method))
            {
                throw new ValueError($"Unknown quantization type, got {quant_method} - supported types are:" +
                    $" {auto.AUTO_QUANTIZER_MAPPING.Keys.ToArray().ToFridenlyString()}");
            }

            var target_cls = auto.AUTO_QUANTIZER_MAPPING[quant_method];

            return target_cls(quantization_config, kwargs); ////to do
        }
    }
}
