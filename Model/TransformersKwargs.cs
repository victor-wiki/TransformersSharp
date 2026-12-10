using TorchSharp;

namespace TransformersSharp.Model
{
    public class TransformersKwargs
    {
        public torch.Tensor num_items_in_batch { get; set; }
        public bool? output_hidden_states { get; set; }
        public bool? output_attentions { get; set; }
        public bool? output_router_logits { get; set; }
        public torch.Tensor cu_seq_lens_q { get; set; }
        public torch.Tensor cu_seq_lens_k { get; set; }
        public int? max_length_q { get; set; }
        public int? max_length_k { get; set; }
        public torch.Tensor position_ids { get; set; }
        public bool? is_causal { get; set; }
        public torch.Tensor seq_idx { get; set; }
    }
}
