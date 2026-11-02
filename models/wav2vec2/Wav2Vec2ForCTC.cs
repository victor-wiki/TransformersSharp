using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.Extension;
using TransformersSharp.Model;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace TransformersSharp.models.wav2vec2
{
    public class Wav2Vec2ForCTC : Wav2Vec2PreTrainedModel
    {
        public override Type config_class { get => typeof(Wav2Vec2Config); set => base.config_class = value; }
        public Wav2Vec2Model wav2vec2;
        public Dropout dropout;
        public Linear lm_head;

        public Wav2Vec2ForCTC() { }

        public Wav2Vec2ForCTC(Wav2Vec2Config config, string target_lang = null, Dictionary<string, dynamic> kwargs = null) : base(config, kwargs: kwargs)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            kwargs["no_tie_weights"] = true;

            this.wav2vec2 = new Wav2Vec2Model(config, kwargs);

            kwargs.pop("no_tie_weights");

            this.dropout = nn.Dropout(config.final_dropout);

            this.target_lang = target_lang;

            if (config.vocab_size is null)
            {
                throw new ValueError($"You are trying to instantiate {this.GetType().Name} with a configuration that " +
                    "does not define the vocabulary size of the language model head. Please " +
                    "instantiate the model as follows: `Wav2Vec2ForCTC.from_pretrained(..., vocab_size=vocab_size)`. " +
                    "or define `vocab_size` of your model's configuration.");
            }

            var output_hidden_size = config.add_adapter ? config.output_hidden_size : config.hidden_size;

            this.lm_head = nn.Linear(output_hidden_size.Value, config.vocab_size.Value);

            this.registerComponents();

            bool prevent_post_init = kwargs.get<bool>("prevent_post_init", false);

            // Initialize weights and apply final processing
            if (!prevent_post_init)
            {
                bool no_tie_weights = kwargs.get<bool>("no_tie_weights", false);

                var to_device = kwargs.get<string>("to_device");

                this.post_init(no_tie_weights);

                if (to_device is not null)
                {
                    torch.set_default_device(to_device);
                }
            }
        }

        /// <summary>
        /// This method overwrites [`~PreTrainedModel.tie_weights`] so that adapter weights can be correctly loaded when
        /// passing `target_lang=...` to `from_pretrained(...)`.
        /// 
        /// This method is **not** supposed to be called by the user and is prone to be changed in the future.
        /// </summary>
        /// <param name="missing_keys"></param>
        /// <param name="recompute_mapping"></param>
        public override async Task tie_weights(HashSet<string> missing_keys = null, bool recompute_mapping = true)
        {
            if (utils.modeling_utils.get_torch_context_manager_or_global_device().type == torch.device("meta").type)
            {
                return;
            }

            // Note that `tie_weights` is usually used to tie input and output embedding weights. The method is re-purposed to
            // correctly load adapter layers for Wav2Vec2 so that we do not have to introduce a new API to
            // [`PreTrainedModel`]. While slightly hacky, Wav2Vec2 never has to tie input and output embeddings, so that it is
            // ok to repurpose this function here.
            target_lang = this.target_lang;

            var adapter_attn_dim = this.config.getattr<int?>("adapter_attn_dim", null);

            if (target_lang is not null && adapter_attn_dim is null)
            {
                throw new ValueError($"Cannot pass `target_lang`: {target_lang} if `config.adapter_attn_dim` is not defined.");
            }
            else if (target_lang is null && adapter_attn_dim is not null)
            {
                LogHelper.LogInfo("By default `target_lang` is set to 'eng'.");
            }
            else if (target_lang is not null)
            {
                await this.load_adapter(target_lang, force_load: true);
            }
        }

        public CausalLMOutput forward(Tensor input_values, Tensor attention_mask = null, Tensor labels = null, Dictionary<string, dynamic> kwargs = null)
        {
            if (labels is not null && (labels.max() >= this.config.vocab_size).item<bool>())
            {
                throw new ValueError($"Label values must be <= vocab_size: {this.config.vocab_size}");
            }

            var outputs = this.wav2vec2.forward(input_values, attention_mask: attention_mask, kwargs: kwargs.clone());

            var hidden_states = outputs.last_hidden_state;
            hidden_states = this.dropout.forward(hidden_states);

            var logits = this.lm_head.forward(hidden_states);

            Tensor loss = null;

            if (labels is not null)
            {
                // retrieve loss input_lengths from attention_mask
                attention_mask = attention_mask is not null ? attention_mask : torch.ones_like(input_values, dtype: torch.@long);

                var input_lengths = this._get_feat_extract_output_lengths(attention_mask.sum(-1)).to(torch.@long);

                // assuming that padded tokens are filled with -100
                // when not being attended to
                var labels_mask = labels >= 0;
                var target_lengths = labels_mask.sum(-1);
                var flattened_targets = labels.masked_select(labels_mask);

                // ctc_loss doesn't support fp16
                var log_probs = nn.functional.log_softmax(logits, dim: -1 /*,dtype: torch.float32*/).transpose(0, 1); ////to do

                loss = nn.functional.ctc_loss(
                   log_probs,
                   flattened_targets,
                   input_lengths,
                   target_lengths,
                   blank: this.config.pad_token_id.Value,
                   reduction: this.config.ctc_loss_reduction == "sum"? Reduction.Sum: (this.config.ctc_loss_reduction=="mean"? Reduction.Mean: Reduction.None),
                   zero_infinity: this.config.ctc_zero_infinity
                );               
            }

            return new CausalLMOutput() { loss = loss, logits = logits, hidden_states = outputs.hidden_states, attentions = outputs.attentions };
        }  
    }
}
