using TorchSharp;
using TransformersSharp.cache_utils;

namespace TransformersSharp.Model
{
    public class ModelForwardInfo
    {
        public torch.Tensor input_features { get; set; }
        public torch.Tensor attention_mask { get; set; }
        public torch.Tensor decoder_input_ids { get; set; }
        public torch.Tensor decoder_attention_mask { get; set; }       
        public torch.Tensor decoder_inputs_embeds { get; set; }
        public torch.Tensor decoder_position_ids { get; set; }
        public torch.Tensor encoder_hidden_states { get; set; }
        public torch.Tensor mask_time_indices { get; set; }
        public torch.Tensor labels { get; set; }
        public dynamic encoder_outputs { get; set; }
        public Cache past_key_values { get; set; }
        public bool? use_cache { get; set; }
        public Dictionary<string, dynamic> kwargs { get; set; }
    }
}
