using SharpUtility.Extension;
using TorchSharp;
using TransformersSharp.Extension;
using TransformersSharp.Helper;
using TransformersSharp.modeling_outputs;
using static TorchSharp.torch;

namespace TransformersSharp.models.wav2vec2
{
    public class Wav2Vec2Model : Wav2Vec2PreTrainedModel
    {
        public Wav2Vec2FeatureEncoder feature_extractor;
        public Wav2Vec2FeatureProjection feature_projection;
        public TorchSharp.Modules.Parameter masked_spec_embed;
        public nn.Module encoder;
        public Wav2Vec2Adapter adapter;

        public Wav2Vec2Model(Wav2Vec2Config config, Dictionary<string, dynamic> kwargs = null) : base(config, kwargs: kwargs)
        {
            this.config = config;
            this.feature_extractor = new Wav2Vec2FeatureEncoder(config);
            this.feature_projection = new Wav2Vec2FeatureProjection(config);

            // model only needs masking vector if mask prob is > 0.0
            if (config.mask_time_prob > 0.0 || config.mask_feature_prob > 0.0)
            {
                this.masked_spec_embed = torch.nn.Parameter(torch.empty(config.hidden_size).uniform_(from: 0, to: 1));
            }

            if (config.do_stable_layer_norm)
            {
                this.encoder = new Wav2Vec2EncoderStableLayerNorm(config);
            }
            else
            {
                this.encoder = new Wav2Vec2Encoder(config);
            }

            this.adapter = config.add_adapter ? new Wav2Vec2Adapter(config) : null;              
        }

        public Wav2Vec2BaseModelOutput forward(Tensor input_values, Tensor attention_mask = null, Tensor mask_time_indices = null, Dictionary<string,dynamic> kwargs = null)
        {
            var extract_features = this.feature_extractor.forward(input_values);
            extract_features = extract_features.transpose(1, 2);

            if(attention_mask is not null)
            {
                // compute reduced attention_mask corresponding to feature vectors
                attention_mask = this._get_feature_vector_attention_mask(extract_features.shape[1], attention_mask, add_adapter: false);
            }

            var result = this.feature_projection.forward(extract_features);

            var hidden_states = result.Item1;
            extract_features = result.Item2;

            hidden_states = this._mask_hidden_states(hidden_states, mask_time_indices : mask_time_indices, attention_mask : attention_mask);

            var encoder_outputs = this.encoder is Wav2Vec2EncoderStableLayerNorm?
                (this.encoder as Wav2Vec2EncoderStableLayerNorm).forward(hidden_states, attention_mask : attention_mask, kwargs: kwargs.clone()):
                (this.encoder as Wav2Vec2Encoder).forward(hidden_states, attention_mask : attention_mask, kwargs: kwargs.clone());

            hidden_states = encoder_outputs.last_hidden_state;

            if(this.adapter is not null)
            {
                hidden_states = this.adapter.forward(hidden_states);
            }

            return new Wav2Vec2BaseModelOutput() { last_hidden_state = hidden_states, extract_features = extract_features };
        }

        /// <summary>
        /// Masks extracted features along time axis and/or along feature axis according to
        /// [SpecAugment](https://huggingface.co/papers/1904.08779).
        /// </summary>
        /// <param name="hidden_states"></param>
        /// <param name="mask_time_indices"></param>
        /// <param name="attention_mask"></param>
        /// <returns></returns>
        private torch.Tensor _mask_hidden_states(Tensor hidden_states, Tensor mask_time_indices=null, Tensor attention_mask = null)
        {
            // `config.apply_spec_augment` can set masking to False
            if(!this.config.getattr<bool>("apply_spec_augment", true))
            {
                return hidden_states;
            }

            // generate indices & apply SpecAugment along time axis
            var sizes = hidden_states.size();

            var batch_size = sizes[0];
            var sequence_length = sizes[1];
            var hidden_size = sizes[2];

            if(mask_time_indices is not null)
            {
                // apply SpecAugment along time axis with given mask_time_indices
                hidden_states[mask_time_indices] = this.masked_spec_embed.to(hidden_states.dtype);
            }
            else if(this.config.mask_time_prob > 0 && this.training)
            {
                var mask_time_indices_array = modeling_wav2vec2.compute_mask_indices((batch_size, sequence_length),
                                                            mask_prob : this.config.mask_time_prob,
                                                            mask_length : this.config.mask_time_length,
                                                            attention_mask : attention_mask,
                                                            min_masks : this.config.mask_time_min_masks);

                var array = TorchHelper.Get2DimensonArray<bool>(mask_time_indices_array);

                mask_time_indices = torch.tensor(array, device: hidden_states.device, dtype: torch.@bool);
                hidden_states[mask_time_indices] = this.masked_spec_embed.to(hidden_states.dtype);
            }

            if(this.config.mask_feature_prob > 0 && this.training)
            {
                // generate indices & apply SpecAugment along feature axis
                var mask_time_indices_array = modeling_wav2vec2.compute_mask_indices(
                                                                    (batch_size, hidden_size),
                                                                    mask_prob: this.config.mask_feature_prob,
                                                                    mask_length: this.config.mask_feature_length,
                                                                    min_masks: this.config.mask_feature_min_masks
                                                                );

                var array = TorchHelper.Get2DimensonArray<bool>(mask_time_indices_array);

                var mask_feature_indices = torch.tensor(array, device: hidden_states.device, dtype: torch.@bool);
                
                mask_feature_indices = mask_feature_indices[TensorIndex.Colon, TensorIndex.None].expand(-1, sequence_length, -1);
                hidden_states[mask_feature_indices] = 0;
            }

            return hidden_states;
        }
    }
}
