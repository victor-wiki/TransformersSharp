using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace TransformersSharp.models.whisper
{
    public class WhisperPositionalEmbedding: Embedding
    {
        public WhisperPositionalEmbedding(int num_positions, int embedding_dim, int? padding_idx = null, double? max_norm = null, double norm_type = 2.0, bool scale_grad_by_freq = false, bool sparse = false, Device? device = null, ScalarType? dtype = null)
            :base(num_positions, embedding_dim, padding_idx, max_norm, norm_type, scale_grad_by_freq, sparse, device, dtype)
        {
        }

        public torch.Tensor forward(torch.Tensor input_ids, long past_key_values_length = 0, torch.Tensor position_ids = null)
        {
            if(position_ids is null)
            {
                return this.weight[(int)past_key_values_length..(int)(past_key_values_length + input_ids.shape[1])];
            }
            else
            {
                return this.weight[position_ids];
            }
        }
    }
}
