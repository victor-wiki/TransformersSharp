using SharpUtility.Helper;
using System;
using System.Collections.Generic;
using System.Reflection;
using System.Text;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.activations;
using TransformersSharp.modeling_layers;
using static TorchSharp.torch;

namespace TransformersSharp.models.whisper
{
    public class WhisperEncoderLayer: GradientCheckpointingLayer
    {
        public int embed_dim { get; set; }
        public WhisperAttention self_attn;
        public LayerNorm self_attn_layer_norm;
        public float dropout { get; set; }
        public Type activation_fn { get; set; }
        public float activation_dropout { get; set; }
        public Linear fc1;
        public Linear fc2;
        public LayerNorm final_layer_norm;

        public WhisperEncoderLayer(WhisperConfig config):base()
        {
            this.embed_dim = config.d_model;
            this.self_attn = new WhisperAttention(
                embed_dim: this.embed_dim,
                num_heads: config.encoder_attention_heads,
                dropout: config.attention_dropout,
                config: config
            );
            this.self_attn_layer_norm = nn.LayerNorm(this.embed_dim);
            this.dropout = config.dropout;
            this.activation_fn = ActivationGlobal.ACT2CLS[config.activation_function];
            this.activation_dropout = config.activation_dropout;
            this.fc1 = nn.Linear(this.embed_dim, config.encoder_ffn_dim);
            this.fc2 = nn.Linear(config.encoder_ffn_dim, this.embed_dim);
            this.final_layer_norm = nn.LayerNorm(this.embed_dim);
        }

        public torch.Tensor forward(torch.Tensor hidden_states, torch.Tensor attention_mask, Dictionary<string, dynamic> kwargs = null)
        {
            var residual = hidden_states;
            hidden_states = this.self_attn_layer_norm.forward(hidden_states);

            (hidden_states, _) = this.self_attn.forward(hidden_states: hidden_states, attention_mask: attention_mask, kwargs: kwargs);

            hidden_states = nn.functional.dropout(hidden_states, p: this.dropout, training: this.training);
            hidden_states = residual + hidden_states;

            residual = hidden_states;
            hidden_states = this.final_layer_norm.forward(hidden_states);

            var instance = Activator.CreateInstance(this.activation_fn, [false]);

            MethodInfo methodInfo = MethodHelper.GetMethod(this.activation_fn, "forward");

            hidden_states = MethodHelper.Invoke(methodInfo, instance, new Dictionary<string, dynamic>() { { "input", this.fc1.forward(hidden_states)} });
            hidden_states = nn.functional.dropout(hidden_states, p: this.activation_dropout, training: this.training);
            hidden_states = this.fc2.forward(hidden_states);
            hidden_states = nn.functional.dropout(hidden_states, p : this.dropout, training: this.training);
            hidden_states = residual + hidden_states;

            if(hidden_states.dtype == torch.float16)
            {
                var clamp_value = torch.finfo(hidden_states.dtype).max - 1000;
                hidden_states = torch.clamp(hidden_states, min: -clamp_value, max: clamp_value);
            }

            return hidden_states;
        }
    }
}
