using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace TransformersSharp.models.wav2vec2
{
    public class Wav2Vec2Attention : nn.Module
    {
        public int embed_dim { get; set; }
        public int num_heads { get; set; }
        public float dropout { get; set; }
        public int head_dim { get; set; }
        public Wav2Vec2Config config { get; set; }
        public float scaling { get; set; }
        public bool is_decoder { get; set; }
        public bool is_causal { get; set; }
        public Linear k_proj;
        public Linear v_proj;
        public Linear q_proj;
        public Linear out_proj;

        public Wav2Vec2Attention(int embed_dim, int num_heads, float dropout = 0.0f,
                                 bool is_decoder = false, bool bias = true, bool is_causal = false, Wav2Vec2Config config = null) : base(nameof(Wav2Vec2Attention))
        {
            this.embed_dim = embed_dim;
            this.num_heads = num_heads;
            this.dropout = dropout;
            this.head_dim = (int)Math.Floor(embed_dim * 1.0 / num_heads);
            this.config = config;

            if ((this.head_dim * num_heads) != this.embed_dim)
            {
                throw new ValueError($"embed_dim must be divisible by num_heads (got `embed_dim`: {this.embed_dim}" +
                    $" and `num_heads`: {num_heads}).");
            }

            this.scaling = (float)Math.Pow(this.head_dim, -0.5);
            this.is_decoder = is_decoder;
            this.is_causal = is_causal;

            this.k_proj = nn.Linear(embed_dim, embed_dim, hasBias: bias);
            this.v_proj = nn.Linear(embed_dim, embed_dim, hasBias: bias);
            this.q_proj = nn.Linear(embed_dim, embed_dim, hasBias: bias);
            this.out_proj = nn.Linear(embed_dim, embed_dim, hasBias: bias);
        }

        public (Tensor, Tensor) forward(Tensor hidden_states, Tensor key_value_states = null, Tensor attention_mask = null,
                                        bool output_attentions = false,
                                        // TODO: we need a refactor so that the different attention modules can get their specific kwargs
                                        // ATM, we have mixed things encoder, decoder, and encoder-decoder attn
                                        Dictionary<string, dynamic> kwargs = null)
        {
            //if key_value_states are provided this layer is used as a cross-attention layer
            // for the decoder
            var is_cross_attention = key_value_states is not null;

            // determine input shapes
            var input_shape = hidden_states.shape.SkipLast(1).ToArray();

            var hidden_shape = Enumerable.Concat(input_shape, [-1, this.head_dim]).ToArray();

            // get query proj
            var query_states = this.q_proj.forward(hidden_states).view(hidden_shape).transpose(1, 2);

            var current_states = is_cross_attention ? key_value_states : hidden_states;
            var kv_shape = Enumerable.Concat(current_states.shape.SkipLast(1).ToArray(), [-1, this.head_dim]).ToArray();
            var key_states = this.k_proj.forward(current_states).view(kv_shape).transpose(1, 2);
            var value_states = this.v_proj.forward(current_states).view(kv_shape).transpose(1, 2);

            var func = modeling_wav2vec2.eager_attention_forward;

            var attention_interface = utils.modeling_utils.ALL_ATTENTION_FUNCTIONS.get_interface(this.config.attn_implementation, func);

            var args = new Dictionary<dynamic, dynamic>()
            {
                { 0, this},
                { 1, query_states},
                { 2, key_states},
                { 3, value_states},
                { 4, attention_mask},
                { "dropout",  !this.training ? 0.0f : this.dropout},
                { "kwargs",  kwargs.clone()}
            };

            dynamic result = result = MethodHelper.Invoke(attention_interface, args);

            var attn_output = result.Item1;
            var attn_weights = result.Item2;

            attn_output = attn_output.reshape(Enumerable.Concat(input_shape, [-1]).ToArray()).contiguous();
            attn_output = this.out_proj.forward(attn_output);

            return (attn_output, attn_weights);
        }
    }
}
