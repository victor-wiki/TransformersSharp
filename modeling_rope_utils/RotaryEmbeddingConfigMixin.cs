using SharpUtility.Extension;
using SharpUtility.Helper;
using TransformersSharp.Extension;

namespace TransformersSharp.modeling_rope_utils
{
    /// <summary>
    /// A Mixin containing the functionality to standardize and validate RoPE parameters.
    /// </summary>
    public class RotaryEmbeddingConfigMixin
    {
        private float default_theta = 10_000.0f;
        private List<string> ignore_keys_at_rope_validation = null;
        private string default_rope_type = "default";  // override only for axial models

        public Dictionary<string, dynamic> rope_parameters { get; set; }
        public int original_max_position_embeddings { get; set; }
        public int max_position_embeddings { get; set; }

        public Dictionary<string, dynamic> convert_rope_params_to_dict(Dictionary<string, dynamic> kwargs)
        {
            var rope_scaling = kwargs.pop("rope_scaling", null);
            this.rope_parameters = rope_scaling ?? this.rope_parameters;
            this.rope_parameters = this.rope_parameters ?? new Dictionary<string, dynamic>();

            // Standardize and validate the correctness of rotary position embeddings parameters. Priority for these parameters is:
            // 1. Values in `rope_parameters` dict (where they should be after standardization)
            // 2. Values in `kwargs` (i.e. it's in config.json but not MyConfig.__init__'s args)
            // 3. Values in the config's attributes (i.e. it's in MyConfig.__init__'s args)
            // 4. Default values (i.e. not present at all but other RoPE parameters are present)
            var rope_theta = kwargs.pop("rope_theta", this.getattr("rope_theta", this.default_theta));

            this.rope_parameters["rope_theta"] = rope_theta;

            var partial_rotary_factor = kwargs.GetValueOrDefault("partial_rotary_factor", this.getattr<string>("partial_rotary_factor", null));

            if (partial_rotary_factor is not null)
            {
                this.rope_parameters["partial_rotary_factor"] = partial_rotary_factor;
                this.ignore_keys_at_rope_validation = Enumerable.Concat((ignore_keys_at_rope_validation ?? new()).ToArray(), ["partial_rotary_factor"]).ToList();
            }

            this.standardize_rope_params();
            return kwargs;
        }

        /// <summary>
        /// Helper to standardize the config's rope params field by ensuring the params are defined for each
        /// later type. For old model the fn will duplicate a single rope param in each layer type (backward compatibility)
        /// </summary>
        public void standardize_rope_params()
        {
            // Move `rope_theta` and `partial_rotary_factor` to the `rope_parameters`, if not there yet
            var rope_theta = this.getattr<dynamic>("rope_theta", null);
            var partial_rotary_factor = this.getattr<dynamic>("partial_rotary_factor", null);

            this.rope_parameters = this.getattr<dynamic>("rope_parameters", null) ?? new Dictionary<string, dynamic>();

            // Deepseekv4 has `layer_types` which are different from `_rope_type_labels`
            var layer_types = this.getattr<List<string>>("_rope_type_labels", this.getattr<List<string>>("layer_types", null));

            // Case 0: no RoPE params defined
            if (!(rope_parameters is not null || rope_theta))
            {
                // partial_rotary_factor without rope_theta is invalid, so we don't check for it here
                LogHelper.LogWarnning("`standardize_rope_params` was called but no RoPE parameters were found.");
                return;
            }
            // Case 1: RoPE param keys do not intersect with possible `layer_types` -> one global dict
            else if (layer_types is null || rope_parameters.Count == 0 || rope_parameters.Keys.Intersect(layer_types ?? new List<string>()).Count() == 0)
            {
                rope_parameters["rope_type"] = rope_parameters.GetValueOrDefault("type", "default");
                rope_parameters["rope_theta"] = rope_theta;

                if (partial_rotary_factor is not null)
                {
                    rope_parameters["partial_rotary_factor"] = partial_rotary_factor;
                }

                // Force set the default type to model's expected `default_rope`. For most models it's a no-op
                // used only to keep BC with old ckpt that require axial rope type
                if (this.default_rope_type != "default" && rope_parameters["rope_type"] == "default")
                {
                    rope_parameters["rope_type"] = this.default_rope_type;
                }

                // Move pretraining-time maximum length to rope parameter dict for RoPE types with scaling
                if (ArrayHelper.GetArray("llama3", "yarn", "longrope").Contains(rope_parameters["rope_type"] as string))
                {
                    if (this.hasattr("original_max_position_embeddings"))
                    {
                        // NOTE: Phi3 (and potentially other models) save `original_max_position_embeddings` field
                        // containing the pretrained value outside rope parameters. This is an exception case where we
                        // give priority to `this.original_max_position_embeddings
                        this.rope_parameters["original_max_position_embeddings"] = this.original_max_position_embeddings;
                    }
                    else
                    {
                        this.rope_parameters["original_max_position_embeddings"] = this.max_position_embeddings;
                    }
                }
            }
            // Case 2: different RoPE for each layer -> several params as nested dict
            else
            {
                foreach (var layer_type in layer_types)
                {
                    // skip if saved with `None` value
                    if (rope_parameters[layer_type] is null)
                    {
                        continue;
                    }

                    rope_parameters[layer_type]["rope_type"] = rope_parameters[layer_type].get("type", "default");
                    rope_parameters[layer_type]["rope_theta"] = rope_theta;

                    if (partial_rotary_factor is not null)
                    {
                        rope_parameters[layer_type]["partial_rotary_factor"] = partial_rotary_factor;
                    }

                    if (ArrayHelper.GetArray("llama3", "yarn", "longrope").Contains(rope_parameters[layer_type]["rope_type"] as string))
                    {
                        this.rope_parameters[layer_type]["original_max_position_embeddings"] = this.max_position_embeddings;
                    }

                    // Force set the default type to model's expected `default_rope`. For most models it's a no-op
                    // used only to keep BC with old ckpt that require axial rope type
                    if (this.default_rope_type != "default" && rope_parameters[layer_type]["rope_type"] == "default")
                    {
                        rope_parameters[layer_type]["rope_type"] = this.default_rope_type;
                    }
                }
            }

            this.rope_parameters = rope_parameters;
        }
    }
}
