using SharpUtility.Helper;
using System;
using System.Collections.Generic;
using System.Formats.Asn1;
using System.Text;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.activations;
using TransformersSharp.cache_utils;
using TransformersSharp.modeling_layers;
using TransformersSharp.tokenization;
using static Tensorboard.CostGraphDef.Types;
using static TorchSharp.torch;

namespace TransformersSharp.models.whisper
{
    public class WhisperDecoderLayer : GradientCheckpointingLayer
    {
        public int embed_dim { get; set; }
        public float dropout { get; set; }
        public float activation_dropout { get; set; }
        public Type activation_fn { get; set; }
        public WhisperAttention self_attn;
        public WhisperAttention encoder_attn;
        public LayerNorm self_attn_layer_norm;
        public LayerNorm encoder_attn_layer_norm;
        public LayerNorm final_layer_norm;
        public Linear fc1;
        public Linear fc2;       


        public WhisperDecoderLayer(WhisperConfig config, int? layer_idx = null):base()
        {
            this.embed_dim = config.d_model;
            this.self_attn = new WhisperAttention(
                   embed_dim: this.embed_dim,
                   num_heads: config.decoder_attention_heads,
                   dropout: config.attention_dropout,
                   is_decoder: true,
                   is_causal: true,
                   layer_idx: layer_idx,
                   config: config);

            this.dropout = config.dropout;
            this.activation_fn = ActivationGlobal.ACT2CLS[config.activation_function];
            this.activation_dropout = config.activation_dropout;
            this.self_attn_layer_norm = nn.LayerNorm(this.embed_dim);
            this.encoder_attn = new WhisperAttention(this.embed_dim,
                config.decoder_attention_heads,
                dropout: config.attention_dropout,
                is_decoder: true,
                layer_idx: layer_idx,
                config: config);
            this.encoder_attn_layer_norm = nn.LayerNorm(this.embed_dim);
            this.fc1 = nn.Linear(this.embed_dim, config.decoder_ffn_dim);
            this.fc2 = nn.Linear(config.decoder_ffn_dim, this.embed_dim);
            this.final_layer_norm = nn.LayerNorm(this.embed_dim);
        }

        public torch.Tensor forward(torch.Tensor hidden_states, torch.Tensor attention_mask = null, torch.Tensor encoder_hidden_states = null,
            torch.Tensor encoder_attention_mask = null, EncoderDecoderCache past_key_values = null, bool? use_cache = true, Dictionary<string, dynamic> kwargs = null)
        {
            var residual = hidden_states;
            hidden_states = this.self_attn_layer_norm.forward(hidden_states);

            // Self Attention
            (hidden_states, _) = this.self_attn.forward(
               hidden_states,
               past_key_values: past_key_values,
               attention_mask: attention_mask,
               kwargs: kwargs);

            hidden_states = nn.functional.dropout(hidden_states, p: this.dropout, training: this.training);
            hidden_states = residual + hidden_states;

            // Cross-Attention Block
            if (encoder_hidden_states is not null)
            {
                residual = hidden_states;
                hidden_states = this.encoder_attn_layer_norm.forward(hidden_states);
                (hidden_states, _) = this.encoder_attn.forward(
                   hidden_states,
                   key_value_states: encoder_hidden_states,
                   attention_mask: encoder_attention_mask,
                   past_key_values: past_key_values,
                   kwargs: kwargs);
                hidden_states = nn.functional.dropout(hidden_states, p: this.dropout, training: this.training);
                hidden_states = residual + hidden_states;
            }

            // Fully Connected
            residual = hidden_states;
            hidden_states = this.final_layer_norm.forward(hidden_states);

            var constructInfo = this.activation_fn.GetConstructors().FirstOrDefault();
            var parameters = constructInfo.GetParameters();
            var callingParameters = new List<object>();

            foreach(var parameter in parameters)
            {
                callingParameters.Add(parameter.DefaultValue);
            }

            var instance = Activator.CreateInstance(this.activation_fn, callingParameters.ToArray());

            var methodInfo = MethodHelper.GetMethod(this.activation_fn, "forward");            

            hidden_states = MethodHelper.Invoke(methodInfo, instance, new Dictionary<string, dynamic>() { { "input", this.fc1.forward(hidden_states) } }) as torch.Tensor;
            hidden_states = nn.functional.dropout(hidden_states, p: this.activation_dropout, training: this.training);
            hidden_states = this.fc2.forward(hidden_states);
            hidden_states = nn.functional.dropout(hidden_states, p: this.dropout, training: this.training);
            hidden_states = residual + hidden_states;

            return hidden_states;
        }
    }
}
