using TorchSharp;
using TransformersSharp.configuration_utils;
using TransformersSharp.Model;
using TransformersSharp.modeling_utils;
using TransformersSharp.quantizers;

namespace TransformersSharp.core_model_loading
{
    public class WeightRenaming : WeightTransform
    {
        public WeightRenaming() { }

        public WeightRenaming(string source_patterns, string target_patterns) :
            base(string.IsNullOrEmpty(source_patterns) ? null : new List<string> { source_patterns }, string.IsNullOrEmpty(target_patterns) ? null : new List<string>() { target_patterns })
        {
            base.Init();
        }

        public WeightRenaming(List<string> source_patterns, List<string> target_patterns) : base(source_patterns, target_patterns)
        {
            base.Init();
        }

        /// <summary>
        /// Collect the tensors here - we use a new dictionary to avoid keeping them in memory in the internal
        /// attribute during the whole process
        /// </summary>
        /// <param name="layer_name"></param>
        /// <param name="model"></param>
        /// <param name="config"></param>
        /// <param name="hf_quantizer"></param>
        /// <param name="loading_info"></param>
        public override async Task<Dictionary<string, List<torch.Tensor>>> convert(string layer_name, PreTrainedModel model = null, PreTrainedConfig config = null, HfQuantizer hf_quantizer = null, LoadStateDictInfo loading_info = null)
        {
            var collected_tensors = await this.materialize_tensors();

            if (collected_tensors.Count == 0)
            {
                return null;
            }

            // Perform renaming op (for a simple WeightRenaming, `this.source_patterns` and `this.target_patterns` can
            // only be of length 1, and are actually the full key names - we also have only 1 single related tensor)
            var target_key = this.target_patterns[0];

            collected_tensors = new Dictionary<string, List<TorchSharp.torch.Tensor>>() { { target_key, collected_tensors[this.source_patterns[0]] } };

            if (hf_quantizer is not null && this.quantization_operation is not null)
            {
                collected_tensors = this.quantization_operation.convert(collected_tensors, source_patterns: this.source_patterns,
                     target_patterns: this.target_patterns,
                     kwargs: new Dictionary<string, dynamic>()
                     {
                         {"full_layer_name", target_key },
                         {"model", model },
                         {"config", config },
                         {"missing_keys", loading_info is not null? loading_info.missing_keys: null }
                     });
            }

            return collected_tensors;
        }
    }
}
