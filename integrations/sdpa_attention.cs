using NumSharp;
using SharpUtility.Extension;
using SharpUtility.Helper;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.Extension;
using TransformersSharp.tokenization;
using TransformersSharp.utils;
using static Tensorboard.CostGraphDef.Types;
using static Tensorboard.TensorShapeProto.Types;
using static TorchSharp.torch;

namespace TransformersSharp.integrations
{
    public class sdpa_attention
    {
        private static bool _is_torch_xpu_available;
        private static bool _is_torch_npu_available;

        static sdpa_attention()
        {
            _is_torch_xpu_available = import_utils.is_torch_xpu_available();
            _is_torch_npu_available = import_utils.is_torch_npu_available();
        }

        public static (torch.Tensor, dynamic) sdpa_attention_forward(torch.nn.Module module, Tensor query, Tensor key, Tensor value,
                           Tensor attention_mask, float dropout = 0.0f, float? scaling = null, bool? is_causal = null, Tensor position_bias = null,
                            Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            if (kwargs.get("output_attentions", false))
            {
                LogHelper.LogWarnning("`sdpa` attention does not support `output_attentions=True`." +
                    " Please set your attention to `eager` if you want any of these features.");
            }

            var sdpa_kwargs = new Dictionary<string, dynamic>();

            if (module.hasattr("num_key_value_groups"))
            {
                var num_key_value_groups = module.getattr<int>("num_key_value_groups", 0);

                if (num_key_value_groups > 1)
                {
                    if (!use_gqa_in_sdpa(attention_mask, key, value))
                    {
                        key = repeat_kv(key, num_key_value_groups);
                        value = repeat_kv(value, num_key_value_groups);
                    }
                    else
                    {
                        sdpa_kwargs["enable_gqa"] = true;
                    }
                }
            }

            var q_length = query.shape[2];
            var kv_length = key.shape[2];

            // Instead of relying on the value set in the module directly, we use the is_causal passed in kwargs if it is presented
            is_causal = is_causal is not null ? is_causal : module.getattr<bool>("is_causal", true);

            // SDPA's Flash Attention (and cuDNN) kernels rely on the `is_causal` flag. However, there are certain conditions:
            // - Not in decoding phase (otherwise we want full attention on the single query token)
            // - Attention mask is not to be provided (even if it is a causal pattern)
            // - Internally, we marked this as compatible with causal, i.e. it is a decoder attention type
            //
            // Quirks on the conditionals:
            // - We avoid inline passing this to the SDPA function directly to support both torch.compile's dynamic shapes and
            // full graph options. Otherwise, dynamic shapes are prevented from compiling.
            // - It is important to check first for the shape, otherwise compile will fail with
            //   `argument 'is_causal' must be bool, not SymBool`.
            // TODO: under `torch.export` with dynamic shapes, `q_length > 1` is a `SymBool` and `and` returns the first falsy
            // operand, so `is_causal` can end up being that `SymBool` (e.g. the seamless_m4t / seamless_m4t_v2 speech
            // encoders). Reordering the conditions fixes it but breaks the compile requirement above, so it should rather be
            // handled on the exporter side. See https://github.com/huggingface/transformers/pull/46196#discussion_r3717333141
            is_causal = q_length > 1 && attention_mask is null && is_causal == true;

            // Shapes (e.g. query.shape[2]) are tensors during jit tracing, resulting in `is_causal` being a tensor.
            // We convert it to a bool for the SDPA kernel that only accepts bools.
            //if(torch.jit.is_tracing() && is_causal is torch.Tensor) ////to do
            //{
            //    is_causal = is_causal.item();
            //}

            // When `is_causal = False` and the `attention_mask` is not of boolean type, the Ascend NPU's SDPA interface cannot utilize the FlashAttentionScore operator，
            // and falls back to small-operator concatenation. To invoke the FlashAttentionScore, the attention_mask must be converted to boolean type.
            // This adaptation ensures the `attention_mask` meets the requirement for using FlashAttentionScore.
            if (_is_torch_npu_available)
            {
                if (attention_mask is not null && attention_mask.dtype != torch.@bool)
                {
                    // Convert to boolean type, making sdpa to force call FlashAttentionScore to improve performance.
                    attention_mask = torch.logical_not(attention_mask.@bool()).to(query.device);
                }
            }

            // This scenario can only happen during prefill with an empty StaticCache. Technically, since sdpa's `is_causal` mask alignment
            // is upper-left, `is_causal=True` is enough to correctly compute the attention. However, sdpa will only dispatch to
            // flash kernel if and only if q_length == kv_length, therefore it is more efficient to slice here and remove the masked tokens
            // rather than to use the other available kernels for such a case.
            // Note that we never compile prefill, and even if the user is doing it on its own, prefill and decode are 2 separate graphs
            // anyway, so altering the shapes is fine here
            if (is_causal == true && attention_mask is null && q_length > 1 && kv_length > q_length)
            {
                key = key[TensorIndex.Colon, TensorIndex.Colon, ..(int)q_length, TensorIndex.Colon];
                value = value[TensorIndex.Colon, TensorIndex.Colon, ..(int)q_length, TensorIndex.Colon];

                // If we have a position_bias, we need to crop it as well (on last dim, which is the kv seq_len dim)
                if (position_bias is not null)
                {
                    position_bias = position_bias[TensorIndex.Colon, TensorIndex.Colon, TensorIndex.Colon, ..(int)q_length];
                }
            }

            // If we have a position_bias, create the correct floating-point mask by combining it with the existing mask, or a causal mask
            // if `is_causal=True`
            if (position_bias is not null)
            {
                attention_mask = create_position_bias_mask(position_bias, attention_mask, is_causal.Value, query, key);
                is_causal = false;
            }

            var attn_output =  scaled_dot_product_attention(
                                query: query,
                                key: key,
                                value: value,
                                attn_mask: attention_mask,
                                dropout_p: dropout,
                                is_causal: is_causal.Value,
                                scale : scaling
                                /*sdpa_kwargs*/); ////to do

            attn_output = attn_output.transpose(1, 2).contiguous();

            return (attn_output, null);
        }

        public static torch.Tensor scaled_dot_product_attention(Tensor query, Tensor key, Tensor value, Tensor attn_mask,
                    float dropout_p = 0.0f, double? scale = null, bool? is_causal = null, Tensor position_bias = null, bool enable_gqa = false)
        {
            var (L, S) = (query.size(-2), key.size(-2));
            var scale_factor = scale is null ? 1.0 / Math.Sqrt(query.size(-1)) : scale;
            var attn_bias = torch.zeros(L, S, dtype: query.dtype, device: query.device);

            if (is_causal == true)
            {
                var temp_mask = torch.ones(L, S, dtype: torch.@bool, device: query.device).tril(diagonal: 0);
                attn_bias.masked_fill_(temp_mask.logical_not(), float.NegativeInfinity);
            }

            if(attn_mask is not null)
            {
                if(attn_mask.dtype == torch.@bool)
                {
                    attn_bias.masked_fill_(attn_mask.logical_not(), float.NegativeInfinity);
                }
                else
                {
                    attn_bias = attn_mask + attn_bias;
                }
            }

            if(enable_gqa)
            {
                key = key.repeat_interleave(torch.floor(query.size(-3) / key.size(-3)), -3);
                value = value.repeat_interleave(torch.floor(query.size(-3) / value.size(-3)), -3);
            }

            var attn_weight = torch.matmul(query, key.transpose(-2, -1)) * scale_factor;
            attn_weight += attn_bias;
            attn_weight = torch.softmax(attn_weight, dim: -1);
            attn_weight = torch.nn.functional.dropout(attn_weight, dropout_p, training: true);

            return attn_weight.matmul(value);
        }

        /// <summary>
        /// Create a floating-point dtype mask to use with sdpa. The mask contains the values of `position_bias` to positions where we should
        /// attend to tokens, and -inf where we should not.It will be added to the QK^T result in the attention, before the softmax.Note    
        /// that using such a mask will usually prevent sdpa from dispatching to the most efficient kernel implementations.
        /// </summary>
        /// <param name="position_bias"></param>
        /// <param name="attention_mask"></param>
        /// <param name="is_causal"></param>
        /// <param name="query"></param>
        /// <param name="key"></param>
        /// <returns></returns>
        public static torch.Tensor create_position_bias_mask(Tensor position_bias, Tensor attention_mask, bool is_causal, Tensor query, Tensor key)
        {
            var min_dtype = torch.finfo(key.dtype).min;
            Tensor position_bias_mask = null;

            // If we don't have a mask already, we need to check causality to be sure to respect it
            if (attention_mask is null)
            {
                // If we were gonna rely on `is_causal`, we need to create a mask to respect causality on top of the position_bias mask
                if (is_causal)
                {
                    var device = key.device;
                    var q_length = query.shape[2];
                    var kv_length = key.shape[2];

                    var causal_mask = torch.arange(q_length, device: device)[TensorIndex.Colon, TensorIndex.None] >= torch.arange(kv_length, device: device)[TensorIndex.None, TensorIndex.Colon];

                    causal_mask = causal_mask.view(1, 1, q_length, kv_length);
                    position_bias_mask = torch.where(causal_mask, position_bias, min_dtype);
                }
                // If it's not causal, we can simply use the position_bias as the additive mask in sdpa
                else
                {
                    position_bias_mask = position_bias;
                }
            }
            else if (attention_mask.dtype == torch.@bool)
            {
                // If we have a boolean mask, superpose both into a single float additive mask to use in sdpa
                position_bias_mask = torch.where(attention_mask, position_bias, min_dtype);
            }
            else
            {
                // A custom float mask is already additive, so we can simply add it to the position_bias
                position_bias_mask = position_bias + attention_mask;
            }

            return position_bias_mask;
        }

        /// <summary>
        /// This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
        /// num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
        /// </summary>
        /// <param name="hidden_states"></param>
        /// <param name="n_rep"></param>
        /// <returns></returns>
        public static torch.Tensor repeat_kv(Tensor hidden_states, int n_rep)
        {
            if (n_rep == 1)
            {
                return hidden_states;
            }

            var shape = hidden_states.shape;
            var batch = shape[0];
            var num_key_value_heads = shape[1];
            var slen = shape[2];
            var head_dim = shape[3];

            hidden_states = hidden_states[TensorIndex.Colon, TensorIndex.Colon, TensorIndex.None, TensorIndex.Colon, TensorIndex.Colon].expand(batch, num_key_value_heads, n_rep, slen, head_dim);

            return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim);
        }

        /// <param name="attention_mask"></param>
        /// <param name="key"></param>
        /// <param name="value"></param>
        /// <returns></returns>
        public static bool use_gqa_in_sdpa(Tensor attention_mask, Tensor key, Tensor value)
        {
            // GQA can only be used under the following conditions
            // 1.cuda or Ascend NPU
            //   - attention_mask is None (otherwise it will fall back to the math kernel)
            //   - key head_dim == value head_dim <= 256 (otherwise it will fall back to the math kernel)
            // 2.xpu
            //   - torch version >= 2.8
            if (_is_torch_xpu_available)
            {
                return true;
            }

            return attention_mask is null && key.shape.LastOrDefault() == value.shape.LastOrDefault() && value.shape.LastOrDefault() <= 256;
        }
    }
}
