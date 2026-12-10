using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;


namespace TransformersSharp.models.whisper
{
    public class WhisperPositionalEmbedding
    {
        public Embedding embedding { get; private set; }

        public WhisperPositionalEmbedding(int num_positions, int embedding_dim, int? padding_idx = null, double? max_norm = null, double norm_type = 2.0, bool scale_grad_by_freq = false, bool sparse = false, Device? device = null, ScalarType? dtype = null)
        {
            this.embedding = nn.Embedding(num_positions, embedding_dim, padding_idx, max_norm, norm_type, scale_grad_by_freq, sparse, device, dtype);
        }

        public torch.Tensor forward(torch.Tensor input_ids, int past_key_values_length = 0, torch.Tensor position_ids = null)
        {
            if(position_ids is null)
            {
                return this.embedding.weight[past_key_values_length..(int)(past_key_values_length + input_ids.shape[1])];
            }
            else
            {
                return this.embedding.weight[position_ids];
            }
        }
    }
}
