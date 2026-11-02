using SharpUtility.Extension;
using TorchSharp;
using TransformersSharp.configuration_utils;
using TransformersSharp.Extension;

namespace TransformersSharp.utils
{
    public class modeling_rope_utils
    {
        // This maps the "rope_type" string field in rope config to the corresponding function to compute the RoPE parameters
        // from the model config. You can append new {'rope_type': callable} pairs to this rope_parameters to enable custom RoPE
        // parameterizations, as long as the callable has the same signature.
        public static readonly Dictionary<string, Delegate> ROPE_INIT_FUNCTIONS = new Dictionary<string, Delegate>()
        {
            {"linear", _compute_linear_scaling_rope_parameters },
            {"dynamic", _compute_dynamic_ntk_parameters },
            {"yarn", _compute_yarn_parameters },
            {"longrope", _compute_longrope_parameters },
            {"llama3", _compute_llama3_parameters },
            {"proportional", _compute_proportional_rope_parameters }
        };

        /// <summary>
        /// Computes the inverse frequencies with proportional RoPE.
        /// </summary>
        /// <param name="config"></param>
        /// <param name="device"></param>
        /// <param name="seq_len"></param>
        /// <param name="layer_type"></param>
        /// <returns></returns>
        public static (torch.Tensor, float) _compute_proportional_rope_parameters(PreTrainedConfig config = null, torch.Device? device = null, long? seq_len = null, string layer_type = null)
        {
            // Sloppy workaround for per-layer-config in gemma4 family which raises error for other models (DS4)
            try
            {
                config = layer_type is not null ? config.per_layer_config[layer_type] : config;
            }
            catch (Exception ex)
            {
            }

            // For backward compatibility standardize the `rope_parameters_dict` if it uses old format
            config.RotaryEmbeddingConfigMixin.standardize_rope_params();
            var rope_parameters_dict = layer_type is not null ? config.RotaryEmbeddingConfigMixin.rope_parameters[layer_type] : config.RotaryEmbeddingConfigMixin.rope_parameters;

            var head_dim = config.getattr("head_dim", Math.Floor(config.getattr<int>("hidden_size", 0) * 1.0 / config.getattr<int>("num_attention_heads", 1)));
            int @base = rope_parameters_dict["rope_theta"];
            var factor = rope_parameters_dict.get("factor", 1.0f);
            var rope_proportion = rope_parameters_dict.get("partial_rotary_factor", 1.0f);

            var attention_factor = 1.0f; // Unused in this type of RoPE

            var rope_angles = (int)(rope_proportion * Math.Floor(head_dim / 2.0));

            var inv_freq_rotated = 1.0 / torch.pow(@base, (torch.arange(0, 2 * rope_angles, 2, dtype: torch.int64).to(device: device).to_type(torch.@float) / head_dim));

            var nope_angles = Math.Floor(head_dim / 2.0) - rope_angles;

            torch.Tensor inv_freq = null;

            if (nope_angles > 0)
            {
                inv_freq = torch.cat([inv_freq_rotated, inv_freq_rotated], dim: 0);
            }
            else
            {
                inv_freq = inv_freq_rotated;
            }

            inv_freq /= factor;

            return (inv_freq, attention_factor);
        }

        /// <summary>
        /// Computes the inverse frequencies for llama 3.1.
        /// </summary>
        /// <param name="config"></param>
        /// <param name="device"></param>
        /// <param name="seq_len"></param>
        /// <param name="layer_type"></param>
        /// <returns></returns>
        public static (torch.Tensor, float) _compute_llama3_parameters(PreTrainedConfig config = null, torch.Device? device = null, long? seq_len = null, string layer_type = null)
        {
            // Sloppy workaround for per-layer-config in gemma4 family which raises error for other models (DS4)
            try
            {
                config = layer_type is not null ? config.per_layer_config[layer_type] : config;
            }
            catch (Exception ex)
            {
            }

            // For backward compatibility standardize the `rope_parameters_dict` if it uses old format
            config.RotaryEmbeddingConfigMixin.standardize_rope_params();
            var rope_parameters_dict = layer_type is not null ? config.RotaryEmbeddingConfigMixin.rope_parameters[layer_type] : config.RotaryEmbeddingConfigMixin.rope_parameters;

            int @base = rope_parameters_dict["rope_theta"];
            var partial_rotary_factor = rope_parameters_dict.get("partial_rotary_factor", 1.0f);
            var head_dim = config.getattr("head_dim", Math.Floor(config.getattr<int>("hidden_size", 0) * 1.0 / config.getattr<int>("num_attention_heads", 1)));
            var dim = (int)(head_dim * partial_rotary_factor);
            var attention_factor = 1.0f; // Unused in this type of RoPE

            // Compute the inverse frequencies
            var inv_freq = 1.0 / torch.pow(@base, (torch.arange(0, dim, 2, dtype: torch.int64).to(device: device).to_type(torch.@float) / dim));

            var factor = rope_parameters_dict["factor"];  // `8` in the original implementation
            var low_freq_factor = rope_parameters_dict["low_freq_factor"];  // `1` in the original implementation
            var high_freq_factor = rope_parameters_dict["high_freq_factor"];  // `4` in the original implementation
            var old_context_len = rope_parameters_dict["original_max_position_embeddings"];  // `8192` in the original implementation

            var low_freq_wavelen = old_context_len * 1.0 / low_freq_factor;
            var high_freq_wavelen = old_context_len * 1.0 / high_freq_factor;

            var wavelen = 2 * Math.PI / inv_freq;
            // wavelen < high_freq_wavelen: do nothing
            // wavelen > low_freq_wavelen: divide by factor
            var inv_freq_llama = torch.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq);
            // otherwise: interpolate between the two, using a smooth factor
            var smooth_factor = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
            var smoothed_inv_freq = (1 - smooth_factor) * inv_freq_llama / factor + smooth_factor * inv_freq_llama;
            var is_medium_freq = ~(wavelen < high_freq_wavelen) * ~(wavelen > low_freq_wavelen);

            inv_freq_llama = torch.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama);

            return (inv_freq_llama, attention_factor);
        }

        /// <summary>
        /// Computes the inverse frequencies with LongRoPE scaling. Please refer to the
        /// [original implementation](https://github.com/microsoft/LongRoPE)
        /// </summary>
        /// <param name="config"></param>
        /// <param name="device"></param>
        /// <param name="seq_len"></param>
        /// <param name="layer_type"></param>
        /// <returns></returns>
        public static (torch.Tensor, float) _compute_longrope_parameters(PreTrainedConfig config = null, torch.Device? device = null, long? seq_len = null, string layer_type = null)
        {
            // Sloppy workaround for per-layer-config in gemma4 family which raises error for other models (DS4)
            try
            {
                config = layer_type is not null ? config.per_layer_config[layer_type] : config;
            }
            catch (Exception ex)
            {
            }

            // For backward compatibility standardize the `rope_parameters_dict` if it uses old format
            config.RotaryEmbeddingConfigMixin.standardize_rope_params();
            var rope_parameters_dict = layer_type is not null ? config.RotaryEmbeddingConfigMixin.rope_parameters[layer_type] : config.RotaryEmbeddingConfigMixin.rope_parameters;

            int @base = rope_parameters_dict["rope_theta"];
            var partial_rotary_factor = rope_parameters_dict.get("partial_rotary_factor", 1.0f);
            var head_dim = config.getattr("head_dim", Math.Floor(config.getattr<int>("hidden_size", 0) * 1.0 / config.getattr<int>("num_attention_heads", 1)));
            var dim = (int)(head_dim * partial_rotary_factor);

            var long_factor = rope_parameters_dict["long_factor"];
            var short_factor = rope_parameters_dict["short_factor"];
            var factor = rope_parameters_dict.get("factor");
            var attention_factor = rope_parameters_dict.get("attention_factor");
            int original_max_position_embeddings = rope_parameters_dict["original_max_position_embeddings"];

            // NOTE: Phi3 (and potentially other models) modify `max_position_embeddings` and have a
            // `original_max_position_embeddings` field containing the pretrained value. They use the ratio between these two
            // values to compute the default attention scaling factor, instead of using `factor`.

            if (factor is null)
            {
                factor = config.RotaryEmbeddingConfigMixin.max_position_embeddings / original_max_position_embeddings;
            }

            // Sets the attention factor as suggested in the paper
            if (attention_factor is null)
            {
                if (factor <= 1.0)
                {
                    attention_factor = 1.0;
                }
                else
                {
                    attention_factor = Math.Sqrt(1 + Math.Log(factor) / Math.Log(original_max_position_embeddings));
                }
            }

            torch.Tensor ext_factors = null;

            // Compute the inverse frequencies -- scaled based on the target sequence length
            if (seq_len is not null && seq_len > original_max_position_embeddings)
            {
                ext_factors = torch.tensor(long_factor, dtype: torch.float32, device: device);
            }
            else
            {
                ext_factors = torch.tensor(short_factor, dtype: torch.float32, device: device);
            }

            var inv_freq_shape = torch.arange(0, dim, 2, dtype: torch.int64, device: device).@float() / dim;
            var inv_freq = 1.0 / (ext_factors * torch.pow(@base, inv_freq_shape));

            return (inv_freq, attention_factor);
        }

        /// <summary>
        /// Computes the inverse frequencies with NTK scaling. Please refer to the
        /// [original paper](https://huggingface.co/papers/2309.00071)
        /// </summary>
        /// <param name="config"></param>
        /// <param name="device"></param>
        /// <param name="seq_len"></param>
        /// <param name="layer_type"></param>
        /// <returns></returns>
        public static (torch.Tensor, float) _compute_yarn_parameters(PreTrainedConfig config = null, torch.Device? device = null, dynamic seq_len = null, string layer_type = null)
        {
            // Sloppy workaround for per-layer-config in gemma4 family which raises error for other models (DS4)
            try
            {
                config = layer_type is not null ? config.per_layer_config[layer_type] : config;
            }
            catch (Exception ex)
            {
            }

            // For backward compatibility standardize the `rope_parameters_dict` if it uses old format
            config.RotaryEmbeddingConfigMixin.standardize_rope_params();
            var rope_parameters_dict = layer_type is not null ? config.RotaryEmbeddingConfigMixin.rope_parameters[layer_type] : config.RotaryEmbeddingConfigMixin.rope_parameters;

            int @base = rope_parameters_dict["rope_theta"];
            var partial_rotary_factor = rope_parameters_dict.get("partial_rotary_factor", 1.0f);
            var head_dim = config.getattr("head_dim", Math.Floor(config.getattr<int>("hidden_size", 0) * 1.0 / config.getattr<int>("num_attention_heads", 1)));
            var dim = (int)(head_dim * partial_rotary_factor);

            var factor = rope_parameters_dict["factor"];
            var attention_factor = rope_parameters_dict.get("attention_factor");
            var mscale = rope_parameters_dict.get<int?>("mscale");
            var mscale_all_dim = rope_parameters_dict.get<int?>("mscale_all_dim");
            int original_max_position_embeddings = rope_parameters_dict["original_max_position_embeddings"];

            // NOTE: DeepSeek-V3 (and potentially other models) have `original_max_position_embeddings` field
            // containing the pretrained value. They use the ratio between `max_position_embeddings` and this value
            // to compute the default attention scaling factor, instead of using `factor`.
            if (factor is null)
            {
                factor = config.RotaryEmbeddingConfigMixin.max_position_embeddings * 1.0 / original_max_position_embeddings;
            }

            Func<float, int?, float> get_mscale = (scale, mscale) =>
            {
                mscale ??= 1;

                if (scale <= 1)
                {
                    return 1.0f;
                }

                return (float)(0.1 * mscale * Math.Log(scale) + 1.0);
            };

            // Sets the attention factor as suggested in the paper
            if (attention_factor is null)
            {
                if (mscale > 0 && mscale_all_dim > 0)
                {
                    attention_factor = (float)(get_mscale(factor, mscale) * 1.0 / get_mscale(factor, mscale_all_dim));
                }
                else
                {
                    attention_factor = get_mscale(factor, null);
                }
            }

            // Optional config options
            // beta_fast/beta_slow: as suggested in the paper, default to 32/1 (correspondingly)
            int? beta_fast = rope_parameters_dict.get<int?>("beta_fast") ?? 32;
            int? beta_slow = rope_parameters_dict.get<int?>("beta_slow") ?? 1;

            // Compute the inverse frequencies
            // Inverse dimension formula to find the dimension based on the number of rotations
            Func<int, int, float, int, float> find_correction_dim = (num_rotations, dim, @base, max_position_embeddings) =>
            {
                return (float)((dim * Math.Log(max_position_embeddings * 1.0 / (num_rotations * 2 * Math.PI))) / (2 * Math.Log(@base)));
            };

            // Find dimension range bounds based on rotations
            Func<int, int, int, int, int, bool, (float, float)> find_correction_range = (low_rot, high_rot, dim, @base, max_position_embeddings, truncate) =>
            {
                var low = find_correction_dim(low_rot, dim, @base, max_position_embeddings);
                var high = find_correction_dim(high_rot, dim, @base, max_position_embeddings);

                if (truncate)
                {
                    low = (float)Math.Floor(low);
                    high = (float)Math.Ceiling(high);
                }

                return (Math.Max(low, 0), Math.Min(high, dim - 1));
            };

            Func<float, float, int, torch.Tensor> linear_ramp_factor = (min, max, dim) =>
            {
                if (min == max)
                {
                    max += 0.001f;  // Prevent singularity
                }

                var linear_func = (torch.arange(dim, dtype: torch.float32) - min) / (max - min);
                var ramp_func = torch.clamp(linear_func, 0, 1);

                return ramp_func;
            };

            // Note on variable naming: "interpolation" comes from the original technique, where we interpolate the position IDs
            // to expand the possible context length. In other words, interpolation = apply scaling factor.
            var pos_freqs = torch.pow(@base, (torch.arange(0, dim, 2).to(device = device).to_type(torch.@float) / dim));
            var inv_freq_extrapolation = 1.0 / pos_freqs;
            var inv_freq_interpolation = 1.0 / (factor * pos_freqs);

            var truncate = config.RotaryEmbeddingConfigMixin.rope_parameters.get("truncate", true);
            var (low, high) = find_correction_range(beta_fast.Value, beta_slow.Value, dim, @base, original_max_position_embeddings, truncate);

            // Get n-dimensional rotational scaling corrected for extrapolation
            var inv_freq_extrapolation_factor = 1 - linear_ramp_factor(low, high, (int)(Math.Floor(dim / 2.0))).to(device: device).to_type(torch.@float);
            var inv_freq = inv_freq_interpolation * (1 - inv_freq_extrapolation_factor) + inv_freq_extrapolation * inv_freq_extrapolation_factor;

            return (inv_freq, attention_factor);
        }

        /// <summary>
        /// Computes the inverse frequencies with NTK scaling. Credits to the Reddit users /u/bloc97 and /u/emozilla
        /// </summary>
        /// <param name="config"></param>
        /// <param name="device"></param>
        /// <param name="seq_len"></param>
        /// <param name="layer_type"></param>
        /// <returns></returns>
        public static (torch.Tensor, float) _compute_dynamic_ntk_parameters(PreTrainedConfig config = null, torch.Device? device = null, dynamic seq_len = null, string layer_type = null)
        {
            // Sloppy workaround for per-layer-config in gemma4 family which raises error for other models (DS4)
            try
            {
                config = layer_type is not null ? config.per_layer_config[layer_type] : config;
            }
            catch (Exception ex)
            {
            }

            // For backward compatibility standardize the `rope_parameters_dict` if it uses old format
            config.RotaryEmbeddingConfigMixin.standardize_rope_params();
            var rope_parameters_dict = layer_type is not null ? config.RotaryEmbeddingConfigMixin.rope_parameters[layer_type] : config.RotaryEmbeddingConfigMixin.rope_parameters;

            var @base = rope_parameters_dict["rope_theta"];
            var partial_rotary_factor = rope_parameters_dict.get("partial_rotary_factor", 1.0f);
            var head_dim = config.getattr("head_dim", Math.Floor(config.getattr<int>("hidden_size", 0) * 1.0 / config.getattr<int>("num_attention_heads", 1)));
            var dim = (int)(head_dim * partial_rotary_factor);
            var factor = rope_parameters_dict["factor"];
            var attention_factor = 1.0f;  // Unused in this type of RoPE

            var max_position_embeddings = config.RotaryEmbeddingConfigMixin.max_position_embeddings;

            // seq_len: default to max_position_embeddings, e.g. at init time
            if (seq_len is null)
            {
                seq_len = max_position_embeddings;
            }
            else if (seq_len is torch.Tensor t)
            {
                seq_len = torch.maximum(t, torch.tensor(max_position_embeddings, dtype: t.dtype, device = t.device));
            }
            else
            {
                seq_len = Math.Max(seq_len, max_position_embeddings);
            }

            // Compute the inverse frequencies
            @base = @base * Math.Pow(((factor * seq_len / max_position_embeddings) - (factor - 1)), (dim / (dim - 2)));

            var inv_freq = 1.0f / torch.pow(@base, (torch.arange(0, dim, 2, dtype: torch.int64).to(device: device).to_type(torch.@float) / dim));

            return (inv_freq, attention_factor);
        }


        /// <summary>
        /// Computes the inverse frequencies with linear scaling. Credits to the Reddit user /u/kaiokendev
        /// </summary>
        /// <param name="config"></param>
        /// <param name="device"></param>
        /// <param name="seq_len"></param>
        /// <param name="layer_type"></param>
        /// <returns></returns>
        public static (torch.Tensor, float) _compute_linear_scaling_rope_parameters(PreTrainedConfig config = null, torch.Device? device = null, long? seq_len = null, string layer_type = null)
        {
            // Sloppy workaround for per-layer-config in gemma4 family which raises error for other models (DS4)
            try
            {
                config = layer_type is not null ? config.per_layer_config[layer_type] : config;
            }
            catch (Exception ex)
            {
            }

            // For backward compatibility standardize the `rope_parameters_dict` if it uses old format
            config.RotaryEmbeddingConfigMixin.standardize_rope_params();
            var rope_parameters_dict = layer_type is not null ? config.RotaryEmbeddingConfigMixin.rope_parameters[layer_type] : config.RotaryEmbeddingConfigMixin.rope_parameters;
            var factor = rope_parameters_dict["factor"];

            // Gets the default RoPE parameters
            var @base = rope_parameters_dict["rope_theta"];
            var partial_rotary_factor = rope_parameters_dict.get("partial_rotary_factor", 1.0f);
            var head_dim = config.getattr<float?>("head_dim", null) ?? Math.Floor(config.getattr<int>("hidden_size", 0) * 1.0 / config.getattr<int>("num_attention_heads", 1));
            var dim = (int)(head_dim * partial_rotary_factor);
            var attention_factor = 1.0f;  // Unused in this type of RoPE

            // Compute the inverse frequencies
            var inv_freq = 1.0f / torch.pow(@base, (torch.arange(0, dim, 2, dtype: torch.int64).to(device: device).to_type(torch.float32) / dim));

            // Then applies linear scaling to the frequencies.
            // NOTE: originally, scaling was applied to the position_ids. However, we get `embs = inv_freq @ position_ids`, so
            // applying scaling to the inverse frequencies is equivalent.
            inv_freq /= factor;

            return (inv_freq, attention_factor);
        }
    }
}
