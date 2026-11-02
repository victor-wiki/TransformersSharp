using TorchSharp;
using TransformersSharp.Model;
using TransformersSharp.modeling_utils;

namespace TransformersSharp.integrations
{
    public class deepspeed
    {
        // keep the config object global to be able to access it anywhere during TrainingArguments life-cycle
        private static dynamic _hf_deepspeed_config_weak_ref = null;

        public static bool is_deepspeed_zero3_enabled()
        {
            if (_hf_deepspeed_config_weak_ref is not null && _hf_deepspeed_config_weak_ref() is not null)
            {
                return _hf_deepspeed_config_weak_ref().is_zero3();
            }
            else
            {
                return false;
            }
        }

        /// <summary>
        /// Loads state dict into a model specifically for Zero3, since DeepSpeed does not support the `transformers`
        /// tensor parallelism API.
        /// </summary>
        /// <param name="model_to_load"></param>
        /// <param name="state_dict"></param>
        /// <param name="load_config"></param>
        /// <returns></returns>
        public static (List<string>, HashSet<string>) load_state_dict_into_zero3_model(PreTrainedModel model_to_load, Dictionary<string, torch.Tensor> state_dict, LoadStateDictConfig load_config = null)
        {
            return (null, null); ////to do
        }
    }
}
