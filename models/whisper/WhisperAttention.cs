using SharpUtility.Helper;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.cache_utils;
using nn = TorchSharp.torch.nn;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.models.whisper
{
    /// <summary>
    /// Multi-headed attention from 'Attention Is All You Need' paper
    /// </summary>
    public class WhisperAttention : nn.Module
    {
        public int embed_dim { get; set; }
        public int num_heads { get; set; }
        public float dropout { get; set; }
        public int head_dim { get; set; }
        public WhisperConfig config { get; set; }
        public float scaling { get; set; }
        public bool is_decoder { get; set; }
        public bool is_causal { get; set; }
        public int? layer_idx { get; set; }

        public Linear k_proj;
        public Linear v_proj;
        public Linear q_proj;
        public Linear out_proj;


        public WhisperAttention(int embed_dim, int num_heads, float dropout = 0.0f, bool is_decoder = false, bool bias = true, bool is_causal = false, int? layer_idx = null, WhisperConfig config = null) : base(nameof(WhisperAttention))
        {
            this.embed_dim = embed_dim;
            this.num_heads = num_heads;
            this.dropout = dropout;
            this.head_dim = (int)Math.Floor(embed_dim * 1.0 / num_heads);
            this.config = config;

            if ((this.head_dim * num_heads) != this.embed_dim)
            {
                throw new ValueError($"embed_dim must be divisible by num_heads (got `embed_dim`: {this.embed_dim}" +
                    " and `num_heads`: {num_heads}).");
            }

            this.scaling = (float)Math.Pow(this.head_dim, -0.5f);
            this.is_decoder = is_decoder;
            this.is_causal = is_causal;

            if (layer_idx is null && is_decoder)
            {
                LogHelper.LogWarnning($"Instantiating a decoder {this.GetName()} without passing `layer_idx` is not recommended and " +
                    "will to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` " +
                    "when creating this class.");
            }

            this.layer_idx = layer_idx;

            this.k_proj = nn.Linear(embed_dim, embed_dim, hasBias: false);
            this.v_proj = nn.Linear(embed_dim, embed_dim, hasBias: bias);
            this.q_proj = nn.Linear(embed_dim, embed_dim, hasBias: bias);
            this.out_proj = nn.Linear(embed_dim, embed_dim, hasBias: bias);
        }

        public (torch.Tensor, torch.Tensor) forward(torch.Tensor hidden_states, torch.Tensor key_value_states = null, Cache past_key_values = null,
            torch.Tensor attention_mask = null, bool output_attentions = false, Dictionary<string, dynamic> kwargs = null)

        {
            // if key_value_states are provided this layer is used as a cross-attention layer
            // for the decoder
            var is_cross_attention = key_value_states is not null;

            var input_shape = hidden_states.shape.SkipLast(1).ToArray();
            var hidden_shape = EnumerableHelper.Concat(input_shape, [-1, this.head_dim]).ToArray();

            // Scaling is susceptible to floating point arithmetics' imprecisions
            // which can lead to different results (this is dependent from model
            // to model, e.g. whisper is one such case). We therefore keep the
            // original order of scaling to follow the original implementation
            // and enforce no scaling (1.0) in the attention call below.
            var query_states = (this.q_proj.forward(hidden_states) * this.scaling).view(hidden_shape).transpose(1, 2).contiguous();

            // Check is encoder-decoder model is being used. Otherwise we'll get `DynamicCache`
            var is_updated = false;

            if (past_key_values is not null && past_key_values is EncoderDecoderCache edc)
            {
                is_updated = edc.is_updated.GetValueOrDefault(this.layer_idx.Value);

                if (is_cross_attention)
                {
                    // after the first generated id, we can subsequently re-use all key/value_states from cache
                    edc.is_updated[this.layer_idx.Value] = true;
                    past_key_values = edc.cross_attention_cache;
                }
                else
                {
                    past_key_values = edc.self_attention_cache;
                }
            }

            // use key_value_states if cross attention
            var current_states = key_value_states is not null ? key_value_states : hidden_states;

            torch.Tensor key_states = null;
            torch.Tensor value_states = null;

            if (is_cross_attention && past_key_values is not null && is_updated)
            {
                // reuse k,v, cross_attentions
                key_states = past_key_values.layers[this.layer_idx.Value].keys; ////to do
                value_states = past_key_values.layers[this.layer_idx.Value].values; ////to do
            }
            else
            {
                // Use the query's batch dimension for kv view so that a different-batch
                // encoder output (e.g. in tests) gets absorbed into the sequence axis,
                // preserving backward-compatible behaviour.
                long[] kv_shape = [input_shape[0], -1, this.num_heads, this.head_dim];
                key_states = this.k_proj.forward(current_states).view(kv_shape).transpose(1, 2).contiguous();
                value_states = this.v_proj.forward(current_states).view(kv_shape).transpose(1, 2).contiguous();

                if (past_key_values is not null)
                {
                    (key_states, value_states) = past_key_values.update(key_states, value_states, this.layer_idx.Value);
                }
            }

            var func = modeling_whisper.eager_attention_forward;

            var attention_interface = utils.modeling_utils.ALL_ATTENTION_FUNCTIONS.get_interface(this.config.attn_implementation, func);

            var args = new Dictionary<dynamic, dynamic>()
            {
                {"module", this },
                {"query", query_states },
                {"key", key_states },
                {"value", value_states },
                {"attention_mask", attention_mask },
                {"dropout", this.training? 0.0f: this.dropout  },
                {"scaling", 1.0f },
                {"output_attentions", output_attentions },
                {"kwargs" , kwargs }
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
