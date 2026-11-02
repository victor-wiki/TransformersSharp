using SharpUtility.Helper;
using TransformersSharp.Extension;
using nn = TorchSharp.torch.nn;

namespace TransformersSharp.modeling_utils
{
    /// <summary>
    /// Base utilities to regroup getters and setters for embeddings.
    /// Introduces the `input_layer_embed` attribute, which indicates
    /// where the input embeddings come from and where they
    /// should be set.
    /// </summary>
    public class EmbeddingAccessMixin
    {
        private string _input_embed_layer = "embed_tokens";  // default layer that holds input embeddings.

        public dynamic lm_head { get; set; }

        /// <summary>
        /// Returns the model's input embeddings.
        /// </summary>
        /// <returns>A torch module mapping vocabulary to hidden states.</returns>
        public nn.Module get_input_embeddings()
        {
            var name = this.getattr<string>("_input_embed_layer", "embed_tokens");

            // 1) Direct attribute (most NLP models).
            var default_embedding = this.getattr<nn.Module>(name, null);

            if (default_embedding != null)
            {
                return default_embedding;
            }

            // 2) Nested embeddings (e.g., this.embeddings.patch_embedding for vision/audio models).
            var embeddings = this.getattr<nn.Module>("embeddings", null);

            if (embeddings != null && ObjectHelper.HasProperty(embeddings, name))
            {
                return embeddings.getattr<nn.Module>(name);
            }

            // 3) Encoder/decoder wrappers (e.g., `this.model.embed_tokens` or similar overrides).
            var model = this.getattr<object>("model", null);

            if (model != null && model.hasattr(name))
            {
                return model.getattr<nn.Module>(name);
            }

            // 4) Multimodal LMs that wrap a text sub-model at `this.language_model`.
            var language_model = this.getattr<object>("language_model");

            if (language_model != null && language_model != this && language_model.hasattr("get_input_embeddings"))
            {
                return (language_model as EmbeddingAccessMixin).get_input_embeddings(); ////to do
            }

            // 5) recurse once into the registered *base* model (e.g. for encoder/decoder)
            var base_model = this.getattr<object>("base_model", null);

            if (base_model != null && base_model != this && base_model.hasattr("get_input_embeddings"))
            {
                return (base_model as EmbeddingAccessMixin).get_input_embeddings();
            }

            throw new NotImplementedException($"`get_input_embeddings` not auto‑handled for {this.GetType().Name}; please override in the subclass.");
        }

        /// <summary>
        /// Fallback setter that handles **~70%** of models in the code-base.
        /// </summary>
        /// <param name="value"></param>
        public void set_input_embeddings(nn.Module value)
        {
            var name = this.getattr<string>("_input_embed_layer", "embed_tokens");

            bool setted = false;

            // 1) Direct attribute (most NLP models)
            if (this.hasattr(name))
            {
                this.setattr(name, value);
                setted = true;
            }

            if (!setted)
            {
                // 2) Nested embeddings (e.g., this.embeddings.patch_embedding for vision models)
                var embeddings = this.getattr<object>("embeddings", null);

                if (embeddings != null && embeddings.hasattr(name))
                {
                    embeddings.setattr(name, value);
                    setted = true;
                }
            }

            if (!setted)
            {
                // 3) encoder/decoder and VLMs like `Gemma3nForConditionalGeneration`
                var model = this.getattr<object>("model", null);

                if (model != null && model.hasattr(name))
                {
                    model.setattr(name, value);
                    setted = true;
                }
            }

            if (!setted)
            {
                // 4) Multimodal LMs that wrap a text sub-model at `this.language_model`.
                var language_model = this.getattr<object>("language_model", null);

                if (language_model != null && language_model != this && language_model.hasattr("set_input_embeddings"))
                {
                    (language_model as EmbeddingAccessMixin).set_input_embeddings(value); ////to do
                    setted = true;
                }
            }

            if (!setted)
            {
                // 5) recurse once into the registered *base* model (e.g. for encoder/decoder)
                var base_model = this.getattr<object>("base_model", null);

                if (base_model != null && base_model != this && base_model.hasattr("set_input_embeddings"))
                {
                    (base_model as EmbeddingAccessMixin).set_input_embeddings(value);

                    setted = true;
                }
            }

            if (!setted)
            {
                throw new NotImplementedException($"`set_input_embeddings` not auto‑handled for {this.GetType().Name}; please override in the subclass.");
            }
        }

        public dynamic get_output_embeddings()
        {
            if (!this.hasattr("lm_head"))
            {
                return null;
            }

            try
            {
                // Speech / vision backbones raise here, so we return null.
                // Legit use of get_input_embs?
                this.get_input_embeddings();
            }
            catch (NotImplementedException ex)
            {
                return null;
            }

            return this.lm_head;
        }

        /// <summary>
        /// Sets the model's output embedding, defaulting to setting new_embeddings to lm_head.
        /// <paramref name="new_embeddings"></paramref>
        /// </summary>
        public void set_output_embeddings(dynamic new_embeddings)
        {
            if (this.hasattr("lm_head"))
            {
                this.lm_head = new_embeddings;
            }
        }
    }
}
