using PyException.common;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace TransformersSharp.models.wav2vec2
{
    /// <summary>
    /// Vector quantization using gumbel softmax. See `[CATEGORICAL REPARAMETERIZATION WITH
    /// GUMBEL-SOFTMAX](https://huggingface.co/papers/1611.01144) for more information.
    /// </summary>
    public class Wav2Vec2GumbelVectorQuantizer : nn.Module
    {
        public int num_groups { get; set; }
        public int num_vars { get; set; }
        public float temperature { get; set; }
        public Parameter codevectors;
        public Linear weight_proj;


        public Wav2Vec2GumbelVectorQuantizer(Wav2Vec2Config config) : base(nameof(Wav2Vec2GumbelVectorQuantizer))
        {
            this.num_groups = config.num_codevector_groups;
            this.num_vars = config.num_codevectors_per_group;

            if (config.codevector_dim % this.num_groups != 0)
            {
                throw new ValueError($"`config.codevector_dim {config.codevector_dim} must be divisible " +
                    $"by `config.num_codevector_groups` {this.num_groups} for concatenation");
            }

            // storage for codebook variables (codewords)
            this.codevectors = nn.Parameter(torch.empty(1, this.num_groups * this.num_vars, (int)Math.Floor(config.codevector_dim * 1.0 / this.num_groups)).to_type(torch.@float));

            this.weight_proj = nn.Linear(config.conv_dim[-1], this.num_groups * this.num_vars);

            // can be decayed for training
            this.temperature = 2;
        }

        public (Tensor, Tensor) forward(Tensor hidden_states, Tensor mask_time_indices = null)
        {
            var batch_size = hidden_states.shape[0];
            var sequence_length = hidden_states.shape[1];
            var hidden_size = hidden_states.shape[2];

            // project to codevector dim
            hidden_states = this.weight_proj.forward(hidden_states);
            hidden_states = hidden_states.view(batch_size * sequence_length * this.num_groups, -1);

            Tensor codevector_probs = null;
            Tensor perplexity = null;

            if (this.training)
            {
                // sample code vector probs via gumbel in differentiateable way
                codevector_probs = gumbel_softmax(hidden_states.@float(), tau: this.temperature, hard: true).type_as(hidden_states);

                // compute perplexity
                var codevector_soft_dist = torch.softmax(hidden_states.view(batch_size * sequence_length, this.num_groups, -1).@float(), dim: -1);

                perplexity = this._compute_perplexity(codevector_soft_dist, mask_time_indices);
            }
            else
            {
                // take argmax in non-differentiable way
                // compute hard codevector distribution (one hot)
                var codevector_idx = hidden_states.argmax(dim: -1);
                codevector_probs = hidden_states.new_zeros(hidden_states.shape).scatter_(-1, codevector_idx.view(-1, 1), 1.0);
                codevector_probs = codevector_probs.view(batch_size * sequence_length, this.num_groups, -1);

                perplexity = this._compute_perplexity(codevector_probs, mask_time_indices);
            }

            codevector_probs = codevector_probs.view(batch_size * sequence_length, -1);

            // use probs to retrieve codevectors
            var codevectors_per_group = codevector_probs.unsqueeze(-1) * this.codevectors;
            var codevectors = codevectors_per_group.view(batch_size * sequence_length, this.num_groups, this.num_vars, -1);
            codevectors = codevectors.sum(-2).view(batch_size, sequence_length, -1);

            return (codevectors, perplexity);
        }

        private torch.Tensor _compute_perplexity(Tensor probs, Tensor mask = null)
        {
            Tensor marginal_probs;

            if (mask is not null)
            {
                var mask_extended = mask.flatten()[TensorIndex.Colon, TensorIndex.None, TensorIndex.None].expand(probs.shape);

                probs = torch.where(mask_extended, probs, torch.zeros_like(probs));
                marginal_probs = probs.sum(dim: 0) / mask.sum();
            }
            else
            {
                marginal_probs = probs.mean(/*dim : 0*/); ////to do
            }

            var perplexity = torch.exp(-torch.sum(torch.xlogy(marginal_probs, marginal_probs), dim: -1)).sum();

            return perplexity;
        }

        public static Tensor gumbel_softmax(Tensor logits, double tau = 1.0, bool hard = false, int dim = -1)
        {
            var gumbelDist = torch.distributions.Gumbel(
                torch.tensor(0.0, device: logits.device, dtype: logits.dtype),
                torch.tensor(1.0, device: logits.device, dtype: logits.dtype));

            var gumbels = gumbelDist.sample(logits.shape);
            var ySoft = nn.functional.softmax((logits + gumbels) / tau, dim);

            if (!hard)
            {
                return ySoft;
            }

            var index = ySoft.argmax(dim, keepdim: true);
            var yHard = torch.zeros_like(logits).scatter_(dim, index, 1.0);

            return (yHard - ySoft.detach()) + ySoft;
        }

    }
}
