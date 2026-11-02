using SharpUtility.Extension;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.Model;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace TransformersSharp.models.wav2vec2
{
    public class Wav2Vec2ForPreTraining : Wav2Vec2PreTrainedModel
    {
        public Wav2Vec2Model wav2vec2;
        public Dropout dropout_features;
        public Linear project_hid;
        public Linear project_q;
        public Wav2Vec2GumbelVectorQuantizer quantizer;

        public Wav2Vec2ForPreTraining(Wav2Vec2Config config, Dictionary<string, dynamic> kwargs = null) : base(config)
        {
            this.wav2vec2 = new Wav2Vec2Model(config);
            this.dropout_features = nn.Dropout(config.feat_quantizer_dropout);

            this.quantizer = new Wav2Vec2GumbelVectorQuantizer(config);

            this.project_hid = nn.Linear(config.hidden_size, config.proj_codevector_dim);
            this.project_q = nn.Linear(config.codevector_dim, config.proj_codevector_dim);

            this.registerComponents();

            bool prevent_post_init = kwargs != null && kwargs.get<bool>("prevent_post_init", false);

            // Initialize weights and apply final processing
            if (!prevent_post_init)
            {
                bool no_tie_weights = kwargs != null && kwargs.get<bool>("no_tie_weights", false);

                this.post_init(no_tie_weights);
            }
        }

        public void set_gumbel_temperature(int temperature)
        {
            this.quantizer.temperature = temperature;
        }

        public void freeze_feature_encoder()
        {
            this.wav2vec2.feature_extractor._freeze_parameters();
        }

        /// <summary>
        /// Compute logits for contrastive loss based using cosine similarity as the distance measure between
        /// `[positive_feature, negative_features]` and `[predicted_features]`. Additionally, temperature can be applied.
        /// </summary>
        /// <param name="target_features"></param>
        /// <param name="negative_features"></param>
        /// <param name="predicted_features"></param>
        /// <param name="temperature"></param>
        /// <returns></returns>
        public Tensor compute_contrastive_logits(Tensor target_features, Tensor negative_features, Tensor predicted_features, float temperature = 1.0f)
        {
            target_features = torch.cat([target_features, negative_features], dim: 0);

            var logits = cosine_similarity(predicted_features.@float(), target_features.@float()/*, dim:-1*/).type_as(target_features); ////to do

            // apply temperature
            logits = logits / temperature;

            return logits;
        }

        public static Tensor cosine_similarity(Tensor a, Tensor b)
        {
            var dot = torch.dot(a, b);
            var norm_a = torch.norm(a);
            var norm_b = torch.norm(b);

            return dot / (norm_a * norm_b);
        }

        public Wav2Vec2ForPreTrainingOutput forward(Tensor input_values, Tensor attention_mask = null, Tensor mask_time_indices = null, Tensor sampled_negative_indices = null, Dictionary<string, dynamic> kwargs = null)
        {
            if (mask_time_indices is not null)
            {
                mask_time_indices = mask_time_indices.to(torch.@bool);
            }

            var outputs = this.wav2vec2.forward(input_values, attention_mask: attention_mask, mask_time_indices: mask_time_indices, kwargs);

            // 1. project all transformed features (including masked) to final vq dim
            var transformer_features = this.project_hid.forward(outputs.last_hidden_state);

            // 2. quantize all (unmasked) extracted features and project to final vq dim
            var extract_features = this.dropout_features.forward(outputs.extract_features);

            if (attention_mask is not null)
            {
                // compute reduced attention_mask corresponding to feature vectors
                attention_mask = this._get_feature_vector_attention_mask(extract_features.shape[1], attention_mask, add_adapter: false);
            }

            var (quantized_features, codevector_perplexity) = this.quantizer.forward(extract_features, mask_time_indices = mask_time_indices);

            quantized_features = quantized_features.to(this.project_q.weight.dtype);
            quantized_features = this.project_q.forward(quantized_features);

            Tensor loss = null;
            Tensor contrastive_loss = null;
            Tensor diversity_loss = null;

            if (sampled_negative_indices is not null)
            {
                var batch_size = quantized_features.shape[0];
                var sequence_length = quantized_features.shape[1];
                var hidden_size = quantized_features.shape[2];

                // for training, we sample negatives
                // 3. sample K negatives (distractors) quantized states for contrastive loss
                //if attention_mask is passed, make sure that padded feature vectors cannot be sampled
                // sample negative quantized vectors BTC => (BxT)C
                var negative_quantized_features = quantized_features.view(-1, hidden_size)[sampled_negative_indices.@long().view(-1)];
                negative_quantized_features = negative_quantized_features.view(batch_size, sequence_length, -1, hidden_size).permute(2, 0, 1, 3);

                // 4. compute logits, corresponding to `logs = sim(c_t, [q_t, \sim{q}_t]) / \kappa`
                // of equation (3) in https://huggingface.co/papers/2006.11477
                var logits = this.compute_contrastive_logits(
                        quantized_features[TensorIndex.None, TensorIndex.Colon],
                        negative_quantized_features,
                        transformer_features,
                        this.config.contrastive_logits_temperature
                    );

                // 5. if a negative vector is identical to the positive (i.e. when codebook utilization is low),
                // its cosine similarity will be masked
                var neg_is_pos = (quantized_features == negative_quantized_features).all(-1);

                if (neg_is_pos.any().item<bool>())
                {
                    logits[1..][neg_is_pos] = float.NegativeInfinity;
                }

                // 6. compute contrastive loss \mathbf{L}_m = cross_entropy(logs) =
                // -log(exp(sim(c_t, q_t)/\kappa) / \sum_{\sim{q}} exp(sim(c_t, \sim{q})/\kappa))
                logits = logits.transpose(0, 2).reshape(-1, logits.size(0));
                var target = ((1 - mask_time_indices.@long()) * -100).transpose(0, 1).flatten();

                contrastive_loss = nn.functional.cross_entropy(logits.@float(), target, reduction: Reduction.Sum);

                // 7. compute diversity loss: \mathbf{L}_d
                var num_codevectors = this.config.num_codevectors_per_group * this.config.num_codevector_groups;
                diversity_loss = ((num_codevectors - codevector_perplexity) / num_codevectors) * mask_time_indices.sum();

                // 8. \mathbf{L} = \mathbf{L}_m + \alpha * \mathbf{L}_d
                loss = contrastive_loss + this.config.diversity_loss_weight * diversity_loss;
            }

            return new Wav2Vec2ForPreTrainingOutput()
            {
                loss = loss,
                projected_states = transformer_features,
                projected_quantized_states = quantized_features,
                codevector_perplexity = codevector_perplexity,
                hidden_states = outputs.hidden_states,
                attentions = outputs.attentions,
                contrastive_loss = contrastive_loss,
                diversity_loss = diversity_loss
            };
        }
    }
}
