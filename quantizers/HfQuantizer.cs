using PyException.common;
using SharpUtility.Extension;
using TransformersSharp.core_model_loading;
using TransformersSharp.modeling_utils;
using TransformersSharp.quantization_config;

namespace TransformersSharp.quantizers
{
    /// <summary>
    /// Abstract class of the HuggingFace quantizer. Supports for now quantizing HF transformers models for inference and/or quantization.
    /// This class is used only for transformers.PreTrainedModel.from_pretrained and cannot be easily used outside the scope of that method
    /// yet.
    /// </summary>
    public class HfQuantizer
    {
        public bool requires_calibration { get; set; }
        public QuantizationConfigMixin quantization_config { get; set; }
        public bool pre_quantized { get; set; }

        public HfQuantizer(QuantizationConfigMixin quantization_config, Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            this.quantization_config = quantization_config;
            this.pre_quantized = kwargs.pop("pre_quantized", true);

            if (!this.pre_quantized && this.requires_calibration)
            {
                throw new ValueError($"The quantization method {quantization_config.quant_method} does require the model to be pre-quantized." +
                    " You explicitly passed `pre_quantized=False` meaning your model weights are not quantized. Make sure to " +
                    "pass `pre_quantized=True` while knowing what you are doing.");
            }
        }

        public virtual void validate_environment(Dictionary<string, dynamic> kwargs)
        {
            return;
        }

        public virtual Dictionary<string, dynamic> update_device_map(Dictionary<string, dynamic> device_map)
        {
            return device_map;
        }

        public virtual dynamic update_tp_plan(dynamic config)
        {
            return config;
        }

        public virtual dynamic update_ep_plan(dynamic config)
        {
            return config;
        }

        /// <summary>
        /// Give the quantizer a chance to rewrite the weight conversion pipeline.
        /// </summary>
        /// <param name="weight_conversions"></param>
        public virtual List<WeightTransform> update_weight_conversions(List<WeightTransform> weight_conversions)
        {
            return Enumerable.Concat(weight_conversions, this.get_weight_conversions()).ToList();
        }

        public virtual List<WeightTransform> get_weight_conversions()
        {
            return new List<WeightTransform>();
        }

        /// <summary>
        /// adjust max_memory argument for infer_auto_device_map() if extra memory is needed for quantization
        /// </summary>
        /// <param name="max_memory"></param>
        /// <returns></returns>
        public virtual Dictionary<dynamic, dynamic> adjust_max_memory(Dictionary<dynamic, dynamic> max_memory)
        {
            return max_memory;
        }

        /// <summary>
        /// Check whether a given param needs to be quantized.
        /// </summary>
        /// <param name="model"></param>
        /// <param name="param_name"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public virtual bool param_needs_quantization(PreTrainedModel model, string param_name, Dictionary<string, dynamic> kwargs = null)
        {
            return false;
        }

        public virtual ConversionOps get_quantize_ops()
        {
            throw new NotImplementedException($"{this.quantization_config.quant_method} is not available yet and will be supported soon.");
        }

        /// <summary>
        /// Post-process the model post weights loading.
        /// Make sure to override the abstract method `_process_model_after_weight_loading`.
        /// </summary>
        /// <param name="model"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public virtual PreTrainedModel postprocess_model(PreTrainedModel model, Dictionary<string, dynamic> kwargs = null)
        {
            model.config.quantization_config = this.quantization_config;

            if (this.pre_quantized && this.quantization_config.dequantize)
            {
                this.remove_quantization_config(model);
            }
            else
            {
                _assign_is_quantized(model);
            }

            return this._process_model_after_weight_loading(model, kwargs);
        }

        protected virtual PreTrainedModel _process_model_after_weight_loading(PreTrainedModel model, Dictionary<string, dynamic> kwargs = null)
        {
            return model;
        }

        private void _assign_is_quantized(PreTrainedModel model)
        {
            ////to do
        }

        /// <summary>
        /// Remove the quantization config from the model.
        /// </summary>
        /// <param name="model"></param>
        public void remove_quantization_config(PreTrainedModel model)
        {
            model.hf_quantizer = null;
            model.config.quantization_config = null;
            model.quantization_method = null;

            model.is_quantized = false;
        }
    }
}
