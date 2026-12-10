using TorchSharp;
using TransformersSharp.cache_utils;

namespace TransformersSharp.modeling_outputs
{
    /// <summary>
    /// Base class for sequence-to-sequence language models outputs.
    /// </summary>
    public class Seq2SeqLMOutput : ModelOutput
    {
        public torch.Tensor loss { get; set; }
        public torch.Tensor logits { get; set; }
        public EncoderDecoderCache past_key_values { get; set; }
        public List<torch.Tensor> decoder_hidden_states { get; set; }
        public List<torch.Tensor> decoder_attentions { get; set; }
        public List<torch.Tensor> cross_attentions { get; set; }
        public torch.Tensor encoder_last_hidden_state { get; set; }
        public List<torch.Tensor> encoder_hidden_states { get; set; }
        public List<torch.Tensor> encoder_attentions { get; set; }
    }
}
