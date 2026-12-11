using Newtonsoft.Json;
using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;
using TransformersSharp.configuration_utils;
using TransformersSharp.Extension;
using TransformersSharp.modeling_utils;
using TransformersSharp.utils;
using static TorchSharp.torch;
using hub = TransformersSharp.utils.hub;

namespace TransformersSharp.generation.configuration_utils
{
    /// <summary>
    /// Class that holds a configuration for a generation task. A `generate` call supports the following generation methods
    /// for text-decoder, text-to-text, speech-to-text, and vision-to-text models:
    /// </summary>
    public class GenerationConfig : PushToHubMixin
    {
        #region Fields
        private string _commit_hash;
        private bool? _from_model_config;

        // Tensor versions of token IDs, set by _prepare_special_tokens() at generation time
        internal dynamic _bos_token_tensor;
        internal dynamic _eos_token_tensor;
        internal Tensor _pad_token_tensor;
        internal Tensor _decoder_start_token_tensor;

        // Hash to detect whether the instance was modified after loading
        private int? _original_object_hash;

        public readonly string[] extra_output_flags = ["output_attentions", "output_hidden_states", "output_scores", "output_logits"];
        #endregion

        #region Properties
        public long? max_length { get; set; }
        public long? max_new_tokens { get; set; }
        public long? min_length { get; set; }
        public int? min_new_tokens { get; set; }
        public bool? early_stopping { get; set; }
        public float? max_time { get; set; }
        public dynamic stop_strings { get; set; }
        public bool? do_sample { get; set; }
        public long? num_beams { get; set; }
        public bool? use_mtp { get; set; }
        public bool? use_cache { get; set; }
        public string cache_implementation { get; set; }
        public Dictionary<string, dynamic> cache_config { get; set; }
        public long? max_cache_len { get; set; }
        public float? temperature { get; set; }
        public int? top_k { get; set; }
        public float? top_p { get; set; }
        public float? min_p { get; set; }
        public float? top_h { get; set; }
        public float? typical_p { get; set; }
        public float? epsilon_cutoff { get; set; }
        public float? eta_cutoff { get; set; }
        public float? repetition_penalty { get; set; }
        public float? encoder_repetition_penalty { get; set; }
        public float? length_penalty { get; set; }
        public int? no_repeat_ngram_size { get; set; }
        public List<List<int>> bad_words_ids { get; set; }
        public bool? renormalize_logits { get; set; }
        public long? forced_bos_token_id { get; set; }
        public dynamic forced_eos_token_id { get; set; }
        public bool? remove_invalid_values { get; set; }
        public (int, float)? exponential_decay_length_penalty { get; set; }
        public List<int> suppress_tokens { get; set; }
        public List<int> begin_suppress_tokens { get; set; }
        public Dictionary<List<int>, float> sequence_bias { get; set; }
        public bool? token_healing { get; set; }
        public float? guidance_scale { get; set; }
        public dynamic watermarking_config { get; set; }
        public int? num_return_sequences { get; set; }
        public bool? output_attentions { get; set; }
        public bool? output_hidden_states { get; set; }
        public bool? output_scores { get; set; }
        public bool? output_logits { get; set; }
        public bool? return_dict_in_generate { get; set; }
        public long? pad_token_id { get; set; }
        public long? bos_token_id { get; set; }
        public dynamic eos_token_id { get; set; }
        public int? encoder_no_repeat_ngram_size { get; set; }
        public long? decoder_start_token_id { get; set; }
        public bool? is_assistant { get; set; }
        public int? num_assistant_tokens { get; set; }
        public string num_assistant_tokens_schedule { get; set; }
        public float? assistant_confidence_threshold { get; set; }
        public int? prompt_lookup_num_tokens { get; set; }
        public int? max_matching_ngram_size { get; set; }
        public int? assistant_early_exit { get; set; }
        public int? assistant_lookbehind { get; set; }
        public int? target_lookbehind { get; set; }
        public float? assistant_ensemble_weight { get; set; }
        public string speculation_type { get; set; }
        public CompileConfig compile_config { get; set; }
        public bool? disable_compile { get; set; }
        public int? prefill_chunk_size { get; set; }
        public string transformers_version { get; set; }
        public bool? return_token_timestamps { get; set; }
        public dynamic return_timestamps { get; set; }
        public bool? is_multilingual { get; set; }
        public dynamic language { get; set; }
        public string task { get; set; }
        public int? num_frames { get; set; }
        public float? logprob_threshold { get; set; }
        public float? compression_ratio_threshold { get; set; }
        public float? no_speech_threshold { get; set; }
        public bool? condition_on_prev_tokens { get; set; }
        public string prompt_condition_type { get; set; }
        public Dictionary<string, long> lang_to_id { get; set; }
        public Dictionary<string, long> task_to_id { get; set; }
        public int? no_timestamps_token_id { get; set; }
        public float? penalty_alpha { get; set; }
        public dynamic dola_layers { get; set; }
        public int? num_beam_groups { get; set; }
        public dynamic constraints { get; set; }
        public dynamic force_words_ids { get; set; }
        public List<List<int>> alignment_heads { get; set; }
        public bool? force_unique_generate_call { get; set; }
        public bool? low_memory { get; set; }
        public List<List<long?>> forced_decoder_ids { get; set; }
        #endregion

        public GenerationConfig() { }

        public GenerationConfig(Dictionary<string, dynamic> kwargs)
        {
            // Snapshot of the attributes the caller explicitly provided (before the `kwargs.pop(...)` calls below
            // consume them). Used by `validate()` to restrict "minor issue" warnings to flags actually set by the user,
            // as opposed to defaults inherited from a model's `generation_config.json`.
            var user_set_attributes = kwargs.Keys;

            // Parameters that control the length of the output
            this.max_length = kwargs.pop("max_length", null);
            this.max_new_tokens = kwargs.pop("max_new_tokens", null);
            this.min_length = kwargs.pop("min_length", null);
            this.min_new_tokens = kwargs.pop("min_new_tokens", null);
            this.early_stopping = kwargs.pop("early_stopping", null);
            this.max_time = kwargs.pop("max_time", null);
            this.stop_strings = kwargs.pop("stop_strings", null);

            // Parameters that control the generation strategy used
            this.do_sample = kwargs.pop("do_sample", null);
            this.num_beams = kwargs.pop("num_beams", null);
            this.use_mtp = kwargs.pop("use_mtp", null);

            // Parameters that control the cache
            this.use_cache = kwargs.pop("use_cache", null);
            this.cache_implementation = kwargs.pop("cache_implementation", null);
            this.cache_config = kwargs.pop("cache_config", null);
            this.max_cache_len = kwargs.pop("max_cache_len", null);

            // Parameters for manipulation of the model output logits
            this.temperature = kwargs.pop("temperature", null);
            this.top_k = kwargs.pop("top_k", null);
            this.top_p = kwargs.pop("top_p", null);
            this.min_p = kwargs.pop("min_p", null);
            this.top_h = kwargs.pop("top_h", null);
            this.typical_p = kwargs.pop("typical_p", null);
            this.epsilon_cutoff = kwargs.pop("epsilon_cutoff", null);
            this.eta_cutoff = kwargs.pop("eta_cutoff", null);
            this.repetition_penalty = kwargs.pop("repetition_penalty", null);
            this.encoder_repetition_penalty = kwargs.pop("encoder_repetition_penalty", null);
            this.length_penalty = kwargs.pop("length_penalty", null);
            this.no_repeat_ngram_size = kwargs.pop("no_repeat_ngram_size", null);
            this.bad_words_ids = kwargs.pop("bad_words_ids", null);
            this.renormalize_logits = kwargs.pop("renormalize_logits", null);
            this.forced_bos_token_id = kwargs.pop("forced_bos_token_id", null);
            this.forced_eos_token_id = kwargs.pop("forced_eos_token_id", null);
            this.remove_invalid_values = kwargs.pop("remove_invalid_values", null);
            this.exponential_decay_length_penalty = kwargs.pop("exponential_decay_length_penalty", null);
            this.suppress_tokens = this.GetTokens(kwargs.pop("suppress_tokens", null));
            this.begin_suppress_tokens = this.GetTokens(kwargs.pop("begin_suppress_tokens", null));
            this.sequence_bias = kwargs.pop("sequence_bias", null);
            this.token_healing = kwargs.pop("token_healing", null);
            this.guidance_scale = kwargs.pop("guidance_scale", null);

            this.watermarking_config = kwargs.pop("watermarking_config", null);

            if (this.watermarking_config is Dictionary<string, dynamic>)
            {
                this.watermarking_config = WatermarkingConfig.from_dict(this.watermarking_config, new Dictionary<string, dynamic>() { { "cls", typeof(WatermarkingConfig) } });
            }

            // Parameters that define the output variables of `generate`
            this.num_return_sequences = kwargs.pop("num_return_sequences", null);
            this.output_attentions = kwargs.pop("output_attentions", null);
            this.output_hidden_states = kwargs.pop("output_hidden_states", null);
            this.output_scores = kwargs.pop("output_scores", null);
            this.output_logits = kwargs.pop("output_logits", null);
            this.return_dict_in_generate = kwargs.pop("return_dict_in_generate", null);

            // Special tokens that can be used at generation time
            this.pad_token_id = kwargs.pop("pad_token_id", null);
            this.bos_token_id = kwargs.pop("bos_token_id", null);
            this.eos_token_id = kwargs.pop("eos_token_id", null);

            // Generation parameters exclusive to encoder-decoder models
            this.encoder_no_repeat_ngram_size = kwargs.pop("encoder_no_repeat_ngram_size", null);
            this.decoder_start_token_id = kwargs.pop("decoder_start_token_id", null);

            // Assistant generation
            this.is_assistant = kwargs.pop("is_assistant", null);
            this.num_assistant_tokens = kwargs.pop("num_assistant_tokens", null);
            this.num_assistant_tokens_schedule = kwargs.pop("num_assistant_tokens_schedule", null);
            this.assistant_confidence_threshold = kwargs.pop("assistant_confidence_threshold", null);
            this.prompt_lookup_num_tokens = kwargs.pop("prompt_lookup_num_tokens", null);
            this.max_matching_ngram_size = kwargs.pop("max_matching_ngram_size", null);
            this.assistant_early_exit = kwargs.pop("assistant_early_exit", null);
            this.assistant_lookbehind = kwargs.pop("assistant_lookbehind", null);
            this.target_lookbehind = kwargs.pop("target_lookbehind", null);
            this.assistant_ensemble_weight = kwargs.pop("assistant_ensemble_weight", null);
            this.speculation_type = kwargs.pop("speculation_type", null);

            // Performance
            this.compile_config = kwargs.pop("compile_config", null);
            this.disable_compile = kwargs.pop("disable_compile", null);

            // Deprecated (moved to the Hub). TODO remove for v5
            this.low_memory = kwargs.pop("low_memory", null);
            this.penalty_alpha = kwargs.pop("penalty_alpha", null);
            this.dola_layers = kwargs.pop("dola_layers", null);
            //this.diversity_penalty = kwargs.pop("diversity_penalty", null);
            this.num_beam_groups = kwargs.pop("num_beam_groups", null);
            this.constraints = kwargs.pop("constraints", null);
            this.force_words_ids = kwargs.pop("force_words_ids", null);
            this.prefill_chunk_size = kwargs.pop("prefill_chunk_size", null);

            // Common attributes
            this._commit_hash = kwargs.pop("_commit_hash", null);
            this._from_model_config = kwargs.pop("_from_model_config", null);
            this.transformers_version = kwargs.pop("transformers_version", null);

            // Additional attributes without default values
            if (this._from_model_config != true)
            {
                // we don't want to copy values from the model config if we're initializing
                // a `GenerationConfig` from a model's default configuration file
                foreach (var item in kwargs)
                {
                    string key = item.Key;
                    dynamic value = item.Value;

                    try
                    {
                        if (key == "forced_decoder_ids")
                        {
                            value = value != null ? (value as IEnumerable<object>).Select(item => (item as List<object>).Select(t => (long?)t).ToList()).ToList() : null;
                        }
                        else if (key == "lang_to_id")
                        {
                            var lang_to_id = value as Dictionary<string, object>;

                            if (lang_to_id != null)
                            {
                                this.lang_to_id ??= new Dictionary<string, long>();

                                foreach (var (k, v) in lang_to_id)
                                {
                                    this.lang_to_id.Add(k, (long)v);
                                }

                                continue;
                            }
                        }
                        else if (key == "task_to_id")
                        {
                            var task_to_id = value as Dictionary<string, object>;

                            if (task_to_id != null)
                            {
                                this.task_to_id ??= new Dictionary<string, long>();

                                foreach (var (k, v) in task_to_id)
                                {
                                    this.task_to_id.Add(k, (long)v);
                                }

                                continue;
                            }
                        }

                        this.setattr(key, value as object);
                    }
                    catch (Exception ex)
                    {
                        LogHelper.LogError($"Can't set {key} with value {value} for {this.GetType().Name}");
                        throw ex;
                    }
                }
            }
            else
            {
                // Ensure backward compatibility for models that use `forced_bos_token_id` within their config
                if (kwargs.GetValueOrDefault("force_bos_token_to_be_generated", false))
                {
                    this.forced_bos_token_id = this.bos_token_id;
                    LogHelper.LogWarnning($"Please make sure the generation config includes `forced_bos_token_id={this.bos_token_id}`. ");
                }
            }

            // Validate the values of the attributes
            this.validate(user_set_attributes: user_set_attributes);
        }

        private List<int> GetTokens(dynamic list)
        {
            if (list is null)
            {
                return null;
            }

            if (list is List<object> objects)
            {
                return objects.Select(item => Convert.ToInt32(item)).ToList();
            }

            return list;
        }

        /// <summary>
        /// Validates the values of the attributes of the [`GenerationConfig`] instance. Raises exceptions in the presence
        /// of parameterization that can be detected as incorrect from the configuration instance alone.
        /// 
        /// Note that some parameters not validated here are best validated at generate runtime, as they may depend on
        /// other inputs and/or the model, such as parameters related to the generation length. 
        /// </summary>
        /// <param name="strict"></param>
        /// <param name="user_set_attributes"></param>
        public void validate(bool strict = false, IEnumerable<string> user_set_attributes = null)
        {
            var minor_issues = new Dictionary<string, dynamic>();// format: {attribute_name: issue_description}

            // 1. Validation of individual attributes
            // 1.1. Decoding attributes
            if (this.max_new_tokens is not null && this.max_new_tokens <= 0)
            {
                throw new ValueError($"`max_new_tokens` must be greater than 0, but is {this.max_new_tokens}.");
            }

            if (this.assistant_ensemble_weight is not null && !(0.0f < this.assistant_ensemble_weight && this.assistant_ensemble_weight < 1.0))
            {
                throw new ValueError($"`assistant_ensemble_weight` must be in the open interval `(0.0, 1.0)`, " +
                    $"but is {this.assistant_ensemble_weight}. Use `null` for standard (lossless) speculative decoding.");
            }

            if (this.pad_token_id is not null && this.pad_token_id < 0)
            {
                minor_issues["pad_token_id"] = $"`pad_token_id` should be positive but got {this.pad_token_id}. This will cause errors when batch " +
                    "generating, if there is padding. Please set `pad_token_id` explicitly as " +
                    "`model.generation_config.pad_token_id=PAD_TOKEN_ID` to avoid errors in generation";
            }

            // 1.2. Cache attributes
            // "paged" re-routes to continuous batching and so it is a valid cache implementation. But we do not want to test
            // it with the `generate` as the other would be, so we we cannot add it to ALL_CACHE_IMPLEMENTATIONS
            var valid_cache_implementations = Enumerable.Concat(generation.ConfigurationUtils.ALL_CACHE_IMPLEMENTATIONS, ["paged"]).ToArray();

            if (this.cache_implementation is not null && !valid_cache_implementations.Contains(this.cache_implementation))
            {
                throw new ValueError($"Invalid `cache_implementation` ({this.cache_implementation}). Choose one of: " +
                    "{valid_cache_implementations}");
            }

            if (this.max_cache_len is not null && !generation.ConfigurationUtils.ALL_STATIC_CACHE_IMPLEMENTATIONS.Contains(this.cache_implementation))
            {
                LogHelper.LogWarnning($"`max_cache_len` is only used with static caches ({generation.ConfigurationUtils.STATIC_CACHE_IMPLEMENTATIONS}); it will be " +
                    $"ignored with `cache_implementation={this.cache_implementation}`.");
            }

            // 1.3. Performance attributes
            if (this.compile_config is not null && !(this.compile_config is CompileConfig))
            {
                throw new ValueError($"You provided `compile_config` as an instance of {this.compile_config.GetType().Name}, but it must be an " +
                    "instance of `CompileConfig`.");
            }

            // 1.4. Watermarking attributes
            if (this.watermarking_config is not null)
            {
                this.watermarking_config.validate();
            }

            // 2. Validation of attribute combinations
            // 2.1. detect sampling-only parameterization when not in sampling mode

            // Note that we check `is not true` in purpose. Boolean fields can also be `null` so we
            // have to be explicit. Value of `null` is same as having `false`, i.e. the default value
            if (this.do_sample != true)
            {
                string greedy_wrong_parameter_msg = "`do_sample` is not set to `true`. However, `{0}` is set to `{1}` -- this flag is " +
                    "only used in sample-based generation modes. You should set `do_sample=true` or unset `{0}`.";

                if (this.temperature is not null && this.temperature != 1.0f && _should_warn("do_sample", "temperature", user_set_attributes))
                {
                    minor_issues["temperature"] = string.Format(greedy_wrong_parameter_msg, "temperature", this.temperature);
                }

                if (this.top_p is not null && this.top_p != 1.0f && _should_warn("do_sample", "top_p", user_set_attributes))
                {
                    minor_issues["top_p"] = string.Format(greedy_wrong_parameter_msg, "top_p", this.top_p);
                }

                if (this.min_p is not null && _should_warn("do_sample", "min_p", user_set_attributes))
                {
                    minor_issues["min_p"] = string.Format(greedy_wrong_parameter_msg, "min_p", this.min_p);
                }

                if (this.top_h is not null && _should_warn("do_sample", "top_h", user_set_attributes))
                {
                    minor_issues["top_h"] = string.Format(greedy_wrong_parameter_msg, "top_h", this.top_h);
                }

                if (this.typical_p is not null && this.typical_p != 1.0f && _should_warn("do_sample", "typical_p", user_set_attributes))
                {
                    minor_issues["typical_p"] = string.Format(greedy_wrong_parameter_msg, "typical_p", this.typical_p);
                }

                if (this.top_k is not null && this.top_k != 50 && _should_warn("do_sample", "top_k", user_set_attributes))
                {
                    minor_issues["top_k"] = string.Format(greedy_wrong_parameter_msg, "top_k", this.top_k);
                }

                if (this.epsilon_cutoff is not null && this.epsilon_cutoff != 0.0f && _should_warn("do_sample", "epsilon_cutoff", user_set_attributes))
                {
                    minor_issues["epsilon_cutoff"] = string.Format(greedy_wrong_parameter_msg, "epsilon_cutoff", this.epsilon_cutoff);
                }

                if (this.eta_cutoff is not null && this.eta_cutoff != 0.0f && _should_warn("do_sample", "eta_cutoff", user_set_attributes))
                {
                    minor_issues["eta_cutoff"] = string.Format(greedy_wrong_parameter_msg, "eta_cutoff", this.eta_cutoff);
                }

                // 2.2. detect beam-only parameterization when not in beam mode. Same provenance filtering as above --
                // both `num_beams` and the beam-only flag must be user-set for the warning to fire.
                if (this.num_beams is null || this.num_beams == 1)
                {
                    var single_beam_wrong_parameter_msg = "`num_beams` is set to {0}. However, `{1}` is set to `{2}` -- this flag is " +
                         "only used in beam-based generation modes. You should set `num_beams>1` or unset `{1}`.";

                    if (this.early_stopping is not null && this.early_stopping != false && _should_warn("num_beams", "early_stopping", user_set_attributes))
                    {
                        minor_issues["early_stopping"] = string.Format(single_beam_wrong_parameter_msg, this.num_beams, "early_stopping", this.early_stopping);
                    }

                    if (this.length_penalty is not null && this.length_penalty != 1.0f && _should_warn("num_beams", "length_penalty", user_set_attributes))
                    {
                        minor_issues["length_penalty"] = string.Format(single_beam_wrong_parameter_msg, this.num_beams, "length_penalty", this.length_penalty);
                    }
                }

                // 2.4. check `num_return_sequences`
                if (this.num_return_sequences is not null && this.num_return_sequences > 1)
                {
                    if (this.num_beams is null || this.num_beams == 1)
                    {
                        if (!(this.do_sample == true))
                        {
                            throw new ValueError("Greedy methods (do_sample != true) without beam search do not support " +
                                $"`num_return_sequences` different than 1 (got {this.num_return_sequences}).");
                        }
                    }
                    else if (this.num_beams is not null && this.num_return_sequences is not null && this.num_return_sequences > this.num_beams)
                    {
                        throw new ValueError($"`num_return_sequences` ({this.num_return_sequences}) has to be smaller or equal to `num_beams` " +
                            $"({this.num_beams}).");
                    }
                }

                // 2.5. check cache-related arguments
                if (this.use_cache == false)
                {
                    // In this case, all cache-related arguments should be unset. However, since `use_cache=false` is often used
                    // passed to `generate` directly to hot-fix cache issues, let's raise a warning instead of an error
                    // (otherwise a user might need to overwrite several parameters).
                    var no_cache_warning = "You have not set `use_cache` to `true`, but {0} is set to {1}." +
                        "{0} will have no effect.";

                    foreach (var arg_name in ArrayHelper.GetArray("cache_implementation", "cache_config"))
                    {
                        if (this.getattr<object>(arg_name) is not null)
                        {
                            minor_issues[arg_name] = string.Format(no_cache_warning, arg_name, this.getattr<object>(arg_name));
                        }
                    }
                }

                // 2.6. other incorrect combinations
                if (this.return_dict_in_generate != true)
                {
                    //foreach (var extra_output_flag in this.extra_output_flags)
                    //{
                    //    if (this.getattr<bool>(extra_output_flag) == true) ////to do ????
                    //    {
                    //        minor_issues[extra_output_flag] = $"`return_dict_in_generate` is NOT set to `true`, but `{extra_output_flag}` is. When " +
                    //            $"`return_dict_in_generate` is not `true`, `{extra_output_flag}` is ignored.";
                    //    }
                    //}
                }

                // 2.7. Forcing a token while suppressing it. If every forced (bos/eos) token is also suppressed, all logits
                // become `-inf` at the forcing step, yielding `nan` probabilities and a generation crash (see #24099).
                if (this.suppress_tokens is not null)
                {
                    var suppressed_tokens = this.suppress_tokens.ToHashSet();

                    foreach (var forced_attr in ArrayHelper.GetArray("forced_bos_token_id", "forced_eos_token_id"))
                    {
                        var forced_tokens = this.getattr<List<int>>(forced_attr)?.ToHashSet();

                        if (forced_tokens is null)
                        {
                            continue;
                        }

                        if (forced_tokens.Count > 0 && forced_tokens.IsSubsetOf(suppressed_tokens))
                        {
                            throw new ValueError($"Every token in `{forced_attr}` ({forced_tokens.OrderBy(item => item).ToArray().ToFridenlyString()}) is also in `suppress_tokens`. " +
                                "Forcing a token while suppressing it sets all logits to `-inf` at the forcing step, which " +
                                "produces `nan` probabilities and crashes generation. Remove the overlapping token(s) from " +
                                $"either `{forced_attr}` or `suppress_tokens` (if you meant to prevent an early EOS token, use " +
                                "`min_new_tokens` instead).");
                        }
                    }
                }

                // 3. Check common issue: passing `generate` arguments inside the generation config
                string[] generate_arguments = ["logits_processor",
                                               "stopping_criteria",
                                               "prefix_allowed_tokens_fn",
                                               "synced_gpus",
                                               "assistant_model",
                                               "streamer",
                                               "negative_prompt_ids",
                                               "negative_prompt_attention_mask"];

                foreach (var arg in generate_arguments)
                {
                    if (this.hasattr(arg))
                    {
                        throw new ValueError($"Argument `{arg}` is not a valid argument of `GenerationConfig`. It should be passed to " +
                            "`generate()` (or a pipeline) directly.");
                    }
                }

                // Finally, handle caught minor issues. With default parameterization, we will throw a minimal warning.
                if (minor_issues.Count > 0)
                {
                    // Full list of issues with potential fixes
                    var info_message = new List<string>();

                    foreach (var item in minor_issues)
                    {
                        var attribute_name = item.Key;
                        var issue_description = item.Value;

                        info_message.Add($"- `{attribute_name}`: {issue_description}");
                    }

                    info_message = info_message.Select(item => item + "\n").ToList();

                    info_message.Add("If you're using a pretrained model, note that some of these attributes may be set through the " +
                        "model's `generation_config.json` file.");

                    if (strict)
                    {
                        throw new ValueError("GenerationConfig is invalid: \n" + string.Join("", info_message));
                    }
                    else
                    {
                        var attributes_with_issues = minor_issues.Keys;
                        var warning_message = $"The following generation flags are not valid and may be ignored: {attributes_with_issues}.";

                        LogHelper.LogWarnning(warning_message);
                        LogHelper.LogInfo(string.Join("", info_message));
                    }
                }
            }
        }

        /// <summary>
        /// Determine if we should raise a warning for the combination `outer_attr` and `inner_attr`, based on whether
        /// they were provided explicitly, i.e. if they were in `user_set_attributes`.
        /// </summary>
        /// <param name="outer_attr"></param>
        /// <param name="inner_attr"></param>
        /// <param name="user_set_attributes"></param>
        /// <returns></returns>
        private bool _should_warn(string outer_attr, string inner_attr, IEnumerable<string> user_set_attributes)
        {
            var outer_sample_set = user_set_attributes is not null && user_set_attributes.Contains(outer_attr);
            var inner_attr_set = user_set_attributes is not null && user_set_attributes.Contains(inner_attr);

            // We should warn only if both are explicitly set, none are set, or only the inner_attr is set while outer_attr is not
            return (outer_sample_set && inner_attr_set) || (!outer_sample_set && !inner_attr_set) || (inner_attr_set && !outer_sample_set);
        }

        /// <summary>
        /// Defaults to be applied when unset by the model OR by the user, such that `model.generate()` works with minimal parameterization.
        /// 
        /// Pretrained checkpoints should set these as appropriate in their `generation_config.json`, to establish
        /// a better default baseline. Be mindful that tests will often use these values.
        /// </summary>
        /// <returns></returns>
        public static Dictionary<string, dynamic> get_default_generation_params()
        {
            return new Dictionary<string, dynamic>()
            {
               {"max_length", 20},
               {"min_length", 0},
               {"do_sample", false},
               {"use_cache", true},
               {"early_stopping", false},
               {"num_beams", 1},
               {"temperature", 1.0f},
               {"top_k", 50},
               {"top_p", 1.0},
               {"typical_p", 1.0f},
               {"repetition_penalty", 1.0f},
               {"length_penalty", 1.0f},
               {"no_repeat_ngram_size", 0},
               {"encoder_no_repeat_ngram_size", 0},
               {"bad_words_ids", null},
               {"num_return_sequences", 1},
               {"output_scores", false},
               {"return_dict_in_generate", false},
               {"forced_bos_token_id", null},
               {"forced_eos_token_id", null},
               {"remove_invalid_values", false},
               {"exponential_decay_length_penalty", null},
               {"suppress_tokens", null},
               {"begin_suppress_tokens", null},
               {"epsilon_cutoff", 0.0},
               {"eta_cutoff", 0.0},
               {"encoder_repetition_penalty", 1.0},
               {"num_assistant_tokens", 20},
               {"num_assistant_tokens_schedule", "constant"},
               {"assistant_confidence_threshold", 0.4f},
               {"assistant_lookbehind", 10},
               { "target_lookbehind", 10},
               // Deprecated arguments (moved to the Hub). TODO joao}, manuel, remove in v4.62.0
               { "num_beam_groups", 1},
               { "diversity_penalty", 0.0f}
           };
        }

        public static (GenerationConfig, Dictionary<string, dynamic>) from_dict(Dictionary<string, dynamic> config_dict, Dictionary<string, dynamic> kwargs = null)
        {
            var return_unused_kwargs = kwargs.pop("return_unused_kwargs", false);

            // Those arguments may be passed along for our internal telemetry.
            // We remove them so they don't appear in `return_unused_kwargs`.
            kwargs.pop("_from_auto", null);
            kwargs.pop("_from_pipeline", null);

            // The commit hash might have been updated in the `config_dict`, we don't want the kwargs to erase that update.
            if (kwargs.ContainsKey("_commit_hash") && config_dict.ContainsKey("_commit_hash"))
            {
                kwargs["_commit_hash"] = config_dict["_commit_hash"];
            }

            // The line below allows model-specific config to be loaded as well through kwargs, with safety checks.
            // See https://github.com/huggingface/transformers/pull/21269
            var cls = kwargs.get("cls", typeof(GenerationConfig)); ////to do

            var dict = new Dictionary<string, dynamic>();

            dict.update(config_dict);
            dict.update(kwargs);

            var constructInfo = cls.GetConstructors().FirstOrDefault(item => item.GetParameters().Count() > 0);
            var callingParameters = new List<object>();

            foreach (var parameter in constructInfo.GetParameters())
            {
                if (parameter.Name == "kwargs")
                {
                    callingParameters.Add(dict);
                }
                else
                {
                    callingParameters.Add(parameter.DefaultValue ?? null);
                }
            }

            var config = Activator.CreateInstance(cls, callingParameters.ToArray()) as GenerationConfig;

            var unused_kwargs = config.update(kwargs: kwargs);

            LogHelper.LogInfo($"Generate config {config}");

            if (return_unused_kwargs)
            {
                return (config, unused_kwargs);
            }
            else
            {
                return (config, null);
            }
        }

        public Dictionary<string, dynamic> update(bool defaults_only = false, bool allow_custom_entries = false, Dictionary<string, dynamic> kwargs = null)
        {
            var to_remove = new List<string>();

            foreach (var item in kwargs)
            {
                var key = item.Key;
                var value = item.Value;

                if (allow_custom_entries && !this.hasattr(key))
                {
                    this.setattr(key, value as object);

                    to_remove.Add(key);
                }
                else if (this.hasattr(key))
                {
                    if (!defaults_only || this.getattr<dynamic>(key) is null)
                    {
                        if (key == "watermarking_config" && ObjectHelper.IsDictionary(value))
                        {
                            value = WatermarkingConfig.from_dict(value);
                        }

                        this.setattr(key, value as object);
                        to_remove.Add(key);
                    }
                }
            }

            // Confirm that the updated instance is still valid. Only attributes *explicitly* updated in this call count
            // as user-set for warning purposes: defaults inherited from a model's config shouldn't emit warnings.
            this.validate(user_set_attributes: to_remove.ToHashSet());

            // Remove all the attributes that were updated, without modifying the input dict
            var unused_kwargs = kwargs.Where(item => !to_remove.Contains(item.Key)).ToDictionary();

            return unused_kwargs;
        }

        public static async Task<(GenerationConfig, Dictionary<string, dynamic>)> from_pretrained(string pretrained_model_name, string config_file_name = null, string cache_dir = null, bool force_download = false, bool local_files_only = false,
                                                dynamic token = null, string revision = "main", Dictionary<string, dynamic> kwargs = null)
        {
            config_file_name = config_file_name is not null ? config_file_name : UtilsInitor.GENERATION_CONFIG_NAME;

            var proxies = kwargs.pop("proxies", null);
            var subfolder = kwargs.pop("subfolder", "");
            var from_pipeline = kwargs.pop("_from_pipeline", null);
            var from_auto_class = kwargs.pop("_from_auto", false);
            var commit_hash = kwargs.pop("_commit_hash", null);

            var user_agent = new Dictionary<string, dynamic> { { "file_type", "config" }, { "from_auto_class", from_auto_class } };

            if (from_pipeline is not null)
            {
                user_agent["using_pipeline"] = from_pipeline;
            }

            var config_path = Path.Combine(pretrained_model_name, config_file_name);
            var is_local = Path.Exists(config_path);

            string resolved_config_file = null;
            string configuration_file = null;

            if (File.Exists(Path.Combine(subfolder, config_path)))
            {
                // Special case when config_path is a local file
                resolved_config_file = config_path;
                is_local = true;
            }
            else
            {
                configuration_file = config_file_name;

                try
                {
                    // Load from local folder or from cache or download from model Hub and cache
                    resolved_config_file = await hub.cached_file(
                           pretrained_model_name,
                           configuration_file,
                           cache_dir: cache_dir,
                           force_download: force_download,
                           proxies: proxies,
                           local_files_only: local_files_only,
                           token: token,
                           user_agent: user_agent,
                           revision: revision,
                           subfolder: subfolder,
                           _commit_hash: commit_hash
                       );

                    commit_hash = hub.extract_commit_hash(resolved_config_file, commit_hash);
                }
                catch (Exception ex)
                {
                    throw new OSError($"Can't load the configuration of '{pretrained_model_name}'. If you were trying to load it" +
                        " from 'https://huggingface.co/models', make sure you don't have a local directory with the same" +
                        $" name. Otherwise, make sure '{pretrained_model_name}' is the correct path to a directory" +
                        " containing a {configuration_file} file");
                }
            }

            Dictionary<string, dynamic> config_dict = null;

            try
            {
                // Load config dict               
                config_dict = _dict_from_json_file(resolved_config_file);
                config_dict["_commit_hash"] = commit_hash;
            }
            catch (Exception)
            {
                throw new OSError($"It looks like the config file at '{resolved_config_file}' is not a valid JSON file.");
            }

            if (is_local)
            {
                LogHelper.LogInfo($"loading configuration file {resolved_config_file}");
            }
            else
            {
                LogHelper.LogInfo($"loading configuration file {configuration_file} from cache at {resolved_config_file}");
            }

            if (kwargs.get("_from_model_config", false))
            {
                return (from_model_config(config_dict), null);
            }
            else if (kwargs.get("return_unused_kwargs", false))
            {
                kwargs["cls"] = typeof(GenerationConfig);

                var (config, unused_kwargs) = from_dict(config_dict, kwargs);
                config._original_object_hash = config.GetHashCode();  // Hash to detect whether the instance was modified

                return (config, unused_kwargs);
            }
            else
            {
                kwargs["cls"] = typeof(GenerationConfig);

                var (config, _) = from_dict(config_dict, kwargs);
                config._original_object_hash = config.GetHashCode();  // Hash to detect whether the instance was modified

                return (config, null);
            }

            return (null, null);
        }

        public static GenerationConfig from_model_config(dynamic model_config)
        {
            Dictionary<string, dynamic> config_dict = !ObjectHelper.IsDictionary(model_config) ?
               JsonHelper.ConvertNestedJson(JsonConvert.DeserializeObject<Dictionary<string, dynamic>>(JsonConvert.SerializeObject(model_config))) : model_config;
            config_dict.pop("_from_model_config", null);

            // Removes all `null` from the model config dict -- this lets the generation config defaults to take hold
            config_dict = config_dict.Where(item => item.Value is not null).ToDictionary();
            GenerationConfig generation_config = from_dict(config_dict, kwargs: new Dictionary<string, dynamic>() { { "return_unused_kwargs", false }, { "_from_model_config", true } }).Item1;

            // Special case: some models have generation attributes set in the decoder. Use them if still unset in the
            // generation config (which in turn is defined from the outer attributes of model config).
            if (ObjectHelper.IsDictionary(model_config))
            {
                string[] decoder_possible_text_config_names = ["decoder", "generator", "text_config"];

                foreach (var text_config_name in decoder_possible_text_config_names)
                {
                    var text_config = model_config.get(text_config_name, null);

                    if (text_config is not null)
                    {
                        model_config = text_config;
                        break;
                    }
                }
            }
            else
            {
                model_config = model_config.get_text_config(decoder: true);
                model_config = model_config.to_dict();
            }

            var default_generation_config = new GenerationConfig();

            foreach (var attr in JsonConvert.DeserializeObject<Dictionary<string, dynamic>>(JsonConvert.SerializeObject(generation_config)))
            {
                var is_unset = generation_config.getattr<dynamic>(attr.Key) == default_generation_config.getattr<dynamic>(attr.Key);

                if ((model_config as Dictionary<string, dynamic>).ContainsKey(attr.Key) && is_unset)
                {
                    generation_config.setattr(attr.Key, model_config[attr.Key] as object);
                }
            }

            // If any `output_...` flag is set to `True`, we ensure `return_dict_in_generate` is set to `True`.
            if (generation_config.return_dict_in_generate != true)
            {
                if (generation_config.extra_output_flags.Any(extra_output_flag => generation_config.getattr<bool>(extra_output_flag, false)))
                {
                    generation_config.return_dict_in_generate = true;
                }
            }

            // Hash to detect whether the instance was modified
            generation_config._original_object_hash = generation_config.GetHashCode();

            return generation_config;
        }

        private static Dictionary<string, dynamic> _dict_from_json_file(string json_file)
        {
            return FileHelper.ReadFileAsJson(json_file);
        }

        /// <summary>
        /// Defaults to be applied when unset by the model OR by the user, such that `model.generate()` works with minimal
        /// parameterization.
        /// 
        /// Pretrained checkpoints should set these as appropriate in their `generation_config.json`, to establish
        /// a better default baseline. Be mindful that tests will often use these values.
        /// </summary>
        /// <returns></returns>
        internal static Dictionary<string, dynamic> _get_default_generation_params()
        {
            return new Dictionary<string, dynamic>()
            {
                {"max_length", 20},
                {"min_length", 0},
                {"do_sample", false},
                {"use_cache", true},
                {"early_stopping", false},
                {"num_beams", 1},
                {"temperature", 1.0f},
                {"top_k", 50},
                {"top_p", 1.0f},
                {"typical_p", 1.0f},
                {"repetition_penalty", 1.0f},
                {"length_penalty", 1.0f},
                {"no_repeat_ngram_size", 0},
                {"encoder_no_repeat_ngram_size", 0},
                {"bad_words_ids", null},
                {"num_return_sequences", 1},
                {"output_scores", false},
                {"return_dict_in_generate", false},
                {"forced_bos_token_id", null},
                {"forced_eos_token_id", null},
                {"remove_invalid_values", false},
                {"exponential_decay_length_penalty", null},
                {"suppress_tokens", null},
                {"begin_suppress_tokens", null},
                {"epsilon_cutoff", 0.0f},
                {"eta_cutoff", 0.0f},
                {"encoder_repetition_penalty", 1.0f},
                {"num_assistant_tokens", 20},
                {"num_assistant_tokens_schedule", "constant"},
                {"assistant_confidence_threshold", 0.4f},
                {"assistant_lookbehind", 10},
                {"target_lookbehind", 10},
                // Deprecated arguments (moved to the Hub). TODO joao}, manuel, remove in v4.62.0
                {"num_beam_groups", 1},
                {"diversity_penalty", 0.0f}
            };
        }

        /// <summary>
        /// Serializes this instance to a Python dictionary.
        /// </summary>
        /// <returns></returns>
        public Dictionary<string, dynamic> to_dict()
        {
            var dict = JsonConvert.DeserializeObject<Dictionary<string, dynamic>>(JsonConvert.SerializeObject(this));

            return JsonHelper.ConvertNestedJson(dict);
        }

        public string get_generation_mode(PreTrainedModel assistant_model = null)
        {
            // TODO joao: find out a way of not depending on external fields (e.g. `assistant_model`), then make this a
            // property and part of the `__repr__`

            string generation_mode = null;

            if (this.constraints is not null || this.force_words_ids is not null)
            {
                generation_mode = GenerationMode.CONSTRAINED_BEAM_SEARCH;
            }
            else if (this.num_beams is null || this.num_beams == 1)
            {
                if (this.do_sample is not true)
                {
                    if (this.top_k is not null
                        && this.top_k > 1
                        && this.penalty_alpha is not null
                        && this.penalty_alpha > 0)
                    {
                        generation_mode = GenerationMode.CONTRASTIVE_SEARCH;
                    }
                    else
                    {
                        generation_mode = GenerationMode.GREEDY_SEARCH;
                    }
                }
                else
                {
                    generation_mode = GenerationMode.SAMPLE;
                }
            }
            else
            {
                if (this.num_beam_groups is not null && this.num_beam_groups > 1)
                {
                    generation_mode = GenerationMode.GROUP_BEAM_SEARCH;
                }
                else if (this.do_sample is true)
                {
                    generation_mode = GenerationMode.BEAM_SAMPLE;
                }
                else
                {
                    generation_mode = GenerationMode.BEAM_SEARCH;
                }
            }

            // Assisted generation may extend some generation modes
            if (assistant_model is not null
                || this.use_mtp == true
                || this.prompt_lookup_num_tokens is not null
                || this.assistant_early_exit is not null)
            {
                if (ArrayHelper.GetArray("greedy_search", "sample").Contains(generation_mode))
                {
                    generation_mode = GenerationMode.ASSISTED_GENERATION;
                }
                else
                {
                    LogHelper.LogWarnning("You've set `assistant_model` or `use_mtp`, which triggers assisted generate. Currently, assisted generate " +
                                         "is only supported with Greedy Search and Sample. However, the base decoding mode (based on " +
                                         $"current flags) is {generation_mode} -- some of the set flags will be ignored.");
                }
            }

            // DoLa generation may extend some generation modes
            // TODO joao, manuel: remove this in v4.62.0
            if (this.dola_layers is not null)
            {
                if (ArrayHelper.GetArray("greedy_search", "sample").Contains(generation_mode))
                {
                    generation_mode = GenerationMode.DOLA_GENERATION;
                }
                else
                {
                    LogHelper.LogWarnning("You've set `dola_layers`, which triggers DoLa generate. Currently, DoLa generate " +
                                          "is only supported with Greedy Search and Sample.  However, the base decoding mode (based on " +
                                          $"current flags) is {generation_mode} -- some of the set flags will be ignored.");
                }
            }

            return generation_mode;
        }
    }
}
