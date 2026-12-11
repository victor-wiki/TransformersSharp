using HuggingFaceHubSharp;
using Newtonsoft.Json.Linq;
using NumSharp;
using NumSharp.Utilities;
using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;
using System.Numerics;
using System.Reflection;
using System.Text.RegularExpressions;
using TokenizersSharp.core;
using TorchSharp;
using TransformersSharp.Extension;
using TransformersSharp.Helper;
using TransformersSharp.utils;
using static TorchSharp.torch;
using hub = TransformersSharp.utils.hub;
using TypeError = PyException.common.TypeError;
using ValueError = PyException.common.ValueError;
using OSError = PyException.common.OSError;

namespace TransformersSharp.tokenization_utils
{
    /// <summary>
    /// Base class for all tokenizer backends.
    /// </summary>
    public class PreTrainedTokenizerBase : PushToHubMixin
    {
        private string _auto_class = null;
        private string _processor_class = null;
        private int? _pad_token_type_id = null;
        protected bool? verbose = null;
        protected List<dynamic> _extra_special_tokens = null;
        private bool? _in_target_context_manager = null;
        protected Tokenizer _tokenizer { get; set; }
        protected Dictionary<string, dynamic> kwargs;

        protected Dictionary<string, AddedToken> _special_tokens_map = null;

        public virtual Dictionary<string, string> vocab_files_names { get; } = new Dictionary<string, string>();
        public Dictionary<string, Dictionary<string, string>> pretrained_vocab_files_map { get; set; } = new Dictionary<string, Dictionary<string, string>>();
        // first name has to correspond to main model input name
        // to make sure `tokenizer.pad(...)` works correctly
        public List<string> model_input_names = ["input_ids", "attention_mask"];
        public string padding_side { get; set; } = "right";
        public string truncation_side { get; set; } = "right";
        public string slow_tokenizer_class { get; set; }
        public bool clean_up_tokenization_spaces { get; set; }
        public bool clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output { get; set; }
        public bool split_special_tokens { get; set; }
        public dynamic backend { get; set; }
        public List<string> files_loaded { get; set; }
        public string unk_token { get; set; }
        public string bos_token { get; set; }
        public string eos_token { get; set; }
        public string pad_token { get; set; }
        public int pad_token_type_id { get; set; }
        public int? pad_token_id { get { return this.__getattr__(nameof(pad_token_id)); } set { this.__setattr__(nameof(pad_token_id), value); } }
        public int? eos_token_id { get { return this.__getattr__(nameof(eos_token_id)); } set { this.__setattr__(nameof(eos_token_id), value); } }
        public int? bos_token_id { get { return this.__getattr__(nameof(bos_token_id)); } set { this.__setattr__(nameof(bos_token_id), value); } }
        public virtual List<int> prefix_tokens { get; }
        public string replace_word_delimiter_char { get; set; }

        // Special tokens support (moved from SpecialTokensMixin)
        // V5: Clean separation of named special tokens from extra special tokens
        public string[] SPECIAL_TOKENS_ATTRIBUTES = [
            "bos_token",
            "eos_token",
            "unk_token",
            "sep_token",
            "pad_token",
            "cls_token",
            "mask_token"
         ];

        public dynamic chat_template { get; set; }
        public dynamic response_template { get; set; }
        public List<dynamic> init_inputs { get; set; }
        public Dictionary<string, dynamic> init_kwargs { get; set; }
        public string name_or_path { get; set; }
        public BigInteger model_max_length { get; set; }
        public Dictionary<string, dynamic> deprecation_warnings { get; set; }

        public static readonly BigInteger VERY_LARGE_INTEGER = new BigInteger(1e30);  // This is used to set the max input length for a model with infinite size input
        public static readonly BigInteger LARGE_INTEGER = new BigInteger(1e20);  // This is used when we need something big but slightly smaller than VERY_LARGE_INTEGER

        /// <summary>
        /// A list of all unique special tokens (named + extra) as strings.
        /// 
        /// Includes both named special tokens (bos_token, eos_token, etc.) and extra special tokens.
        /// Converts tokens of `tokenizers.AddedToken` type to string.
        /// </summary>
        public List<string> all_special_tokens
        {
            get
            {
                var seen = new HashSet<string>();
                var all_toks = new List<string>();

                if (this._special_tokens_map.HasValue())
                {
                    // Add named special tokens
                    foreach (var attr in this.SPECIAL_TOKENS_ATTRIBUTES)
                    {
                        var value = this._special_tokens_map.GetValueOrDefault(attr);

                        if (value is not null)
                        {
                            var token_str = value.ToString();

                            if (!seen.Contains(token_str))
                            {
                                all_toks.Add(token_str);
                                seen.Add(token_str);
                            }
                        }
                    }
                }               

                if(this._extra_special_tokens.HasValue())
                {
                    //Add extra special tokens
                    foreach (var token in this._extra_special_tokens)
                    {
                        var token_str = token.ToString();

                        if (!seen.Contains(token_str))
                        {
                            all_toks.Add(token_str);
                            seen.Add(token_str);
                        }
                    }
                }                

                return all_toks;
            }
        }

        public List<int> all_special_ids
        {
            get
            {
                return this.convert_tokens_to_ids(this.all_special_tokens);
            }
        }

        public PreTrainedTokenizerBase(Dictionary<string, dynamic> kwargs)
        {
            this.kwargs = kwargs;
        }

        public virtual void Init()
        {
            this.init_inputs = new List<dynamic>();

            // V5: Convert deprecated additional_special_tokens to extra_special_tokens before storing init_kwargs
            if (kwargs.ContainsKey("additional_special_tokens") && !kwargs.ContainsKey("extra_special_tokens"))
            {
                kwargs["extra_special_tokens"] = kwargs.pop("additional_special_tokens");
            }

            this.init_kwargs = kwargs.clone();
            this.name_or_path = kwargs.pop("name_or_path", "");
            this._processor_class = kwargs.pop("processor_class", null);

            this._pad_token_type_id = 0;
            this.verbose = kwargs.pop("verbose", false);

            // V5: Separate storage for named special tokens and extra special tokens
            this._special_tokens_map = this.SPECIAL_TOKENS_ATTRIBUTES.ToDictionary(item => item, item => default(AddedToken));
            this._extra_special_tokens = new List<dynamic>();  // List of extra model-specific special tokens

            // V5: track both explicit and auto-detected model-specific tokens
            var explicit_model_specific_tokens = kwargs.pop("model_specific_special_tokens", null) as Dictionary<string, dynamic>;

            if (explicit_model_specific_tokens is null)
            {
                explicit_model_specific_tokens = new Dictionary<string, dynamic>();
            }
            else if (!(explicit_model_specific_tokens is Dictionary<string, dynamic>)) ////to do
            {
                throw new TypeError("model_specific_special_tokens must be a dictionary of token name to token value");
            }

            var auto_model_specific_tokens = new Dictionary<string, dynamic>();

            // Directly set hidden values to allow init with tokens not yet in vocab
            foreach (var key in kwargs.Keys)
            {
                dynamic value = null;

                if (this.SPECIAL_TOKENS_ATTRIBUTES.Contains(key))
                {
                    value = kwargs.pop(key);

                    if (value is null)
                    {
                        continue;
                    }

                    if (value is string || value is AddedToken)
                    {
                        this._special_tokens_map[key] = value is string? new AddedToken(value): value;

                        if (this.hasattr(key))
                        {
                            this.setattr(key, (value as object).ToString());
                        }
                    }
                    else
                    {
                        throw new TypeError($"Special token {key} has to be either str or AddedToken but got: {value.GetType().Name}");
                    }
                }
                else if (key == "extra_special_tokens")
                {
                    value = kwargs.pop(key);

                    if (value is null)
                    {
                        continue;
                    }

                    if (ObjectHelper.IsDictionary(value))
                    {
                        this._set_model_specific_special_tokens(special_tokens: value);
                    }
                    else if (ObjectHelper.IsListOrTuple(value))
                    {
                        this._extra_special_tokens = value as List<dynamic>;
                    }
                    else
                    {
                        throw new TypeError("extra_special_tokens must be a list/tuple of tokens or a dict of named tokens");
                    }
                }
                else if (key.EndsWith("_token") && !this.SPECIAL_TOKENS_ATTRIBUTES.Contains(key) && (kwargs[key] is string || kwargs[key] is AddedToken))
                {
                    value = kwargs.pop(key);

                    if (value is null)
                    {
                        continue;
                    }

                    auto_model_specific_tokens[key] = value;
                }
            }

            // For backward compatibility we fallback to set model_max_length from max_len if provided
            var model_max_length = kwargs.pop("model_max_length", (long?)kwargs.pop("max_len", null));
            this.model_max_length = model_max_length is not null ? model_max_length : tokenization_utils_base.VERY_LARGE_INTEGER;

            this.padding_side = kwargs.pop("padding_side", this.padding_side);

            if (!ArrayHelper.GetArray("right", "left").Contains(this.padding_side))
            {
                throw new ValueError($"Padding side should be selected between 'right' and 'left', current value: {this.padding_side}");
            }

            this.truncation_side = kwargs.pop("truncation_side", this.truncation_side);

            if (!ArrayHelper.GetArray("right", "left").Contains(this.truncation_side))
            {
                throw new ValueError($"Truncation side should be selected between 'right' and 'left', current value: {this.truncation_side}");
            }

            this.model_input_names = kwargs.pop("model_input_names", this.model_input_names);

            // By default, do not clean up tokenization spaces for both fast and slow tokenizers
            this.clean_up_tokenization_spaces = kwargs.pop("clean_up_tokenization_spaces", false);

            this.clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output = kwargs.pop("clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output", false);

            // By default, do not split special tokens for both fast and slow tokenizers
            this.split_special_tokens = kwargs.pop("split_special_tokens", false);

            this._in_target_context_manager = false;

            this.chat_template = kwargs.pop("chat_template", null);

            if (ObjectHelper.IsListOrTuple(this.chat_template))
            {
                // Chat templates are stored as lists of dicts with fixed key names,
                // we reconstruct that into a single dict while loading them.
                var chart_template_dict = new Dictionary<string, dynamic>();

                foreach (var template in this.chat_template)
                {
                    chart_template_dict.Add(template["name"], template["template"]);
                }

                this.chat_template = chart_template_dict;
            }

            this.response_template = kwargs.pop("response_template", null);

            kwargs.pop("response_schema", null); // Silently drop the legacy response parser if present

            var model_specific_tokens = new Dictionary<string, dynamic>();

            model_specific_tokens.update(auto_model_specific_tokens);
            model_specific_tokens.update(explicit_model_specific_tokens);

            if (model_specific_tokens.Count > 0)
            {
                this._set_model_specific_special_tokens(special_tokens: model_specific_tokens);
            }

            this.deprecation_warnings = new Dictionary<string, dynamic>();

            // Backend information (V5: tracking which backend and files were used)
            this.backend = kwargs.pop("backend", null);
            this.files_loaded = kwargs.pop("files_loaded", new List<string>());
        }

        /// <summary>
        /// Main method to tokenize and prepare for the model one or several sequence(s) or one or several pair(s) of
        /// sequences.
        /// </summary>
        /// <param name="text"></param>
        /// <param name="text_pair"></param>
        /// <param name="text_target"></param>
        /// <param name="text_pair_target"></param>
        /// <param name="add_special_tokens"></param>
        /// <param name="padding"></param>
        /// <param name="truncation"></param>
        /// <param name="max_length"></param>
        /// <param name="stride"></param>
        /// <param name="is_split_into_words"></param>
        /// <param name="pad_to_multiple_of"></param>
        /// <param name="padding_side"></param>
        /// <param name="return_tensors"></param>
        /// <param name="return_token_type_ids"></param>
        /// <param name="return_attention_mask"></param>
        /// <param name="return_overflowing_tokens"></param>
        /// <param name="return_special_tokens_mask"></param>
        /// <param name="return_offsets_mapping"></param>
        /// <param name="return_length"></param>
        /// <param name="verbose"></param>
        /// <param name="tokenizer_kwargs"></param>
        /// <param name="kwagrs"></param>
        public dynamic call(dynamic text = null, dynamic text_pair = null, dynamic text_target = null, dynamic text_pair_target = null, bool add_special_tokens = true,
            dynamic padding = null, dynamic truncation = null, BigInteger? max_length = null, int stride = 0, bool is_split_into_words = false,
            int? pad_to_multiple_of = null, string padding_side = null, string return_tensors = null, bool? return_token_type_ids = null,
            bool? return_attention_mask = null, bool return_overflowing_tokens = false, bool return_special_tokens_mask = false,
            bool return_offsets_mapping = false, bool return_length = false, bool verbose = true, Dictionary<string, dynamic> tokenizer_kwargs = null,
            Dictionary<string, dynamic> kwagrs = null)
        {
            padding ??= false;
            truncation ??= false;

            // To avoid duplicating
            var all_kwargs = new Dictionary<string, dynamic>()
            {
                {"add_special_tokens", add_special_tokens},
                {"padding", padding},
                {"truncation", truncation},
                {"max_length", max_length},
                {"stride", stride},
                {"is_split_into_words", is_split_into_words},
                {"pad_to_multiple_of", pad_to_multiple_of},
                {"padding_side", padding_side},
                {"return_tensors", return_tensors},
                {"return_token_type_ids", return_token_type_ids},
                {"return_attention_mask", return_attention_mask},
                {"return_overflowing_tokens", return_overflowing_tokens},
                {"return_special_tokens_mask", return_special_tokens_mask},
                {"return_offsets_mapping", return_offsets_mapping},
                {"return_length", return_length},
                {"split_special_tokens", kwargs.pop("split_special_tokens", this.split_special_tokens)},
                { "verbose", verbose}
            };

            var max_target_length = kwargs.pop("max_target_length", null);

            // First merge tokenizer_kwargs, then other kwargs (explicit params take precedence)
            if (tokenizer_kwargs is not null)
            {
                all_kwargs.update(tokenizer_kwargs);
            }

            all_kwargs.update(kwargs);

            if (text is null && text_target is null)
            {
                throw new ValueError("You need to specify either `text` or `text_target`.");
            }

            var result = this._get_padding_truncation_strategies(
                padding: all_kwargs.pop("padding", false),
                truncation: all_kwargs.pop("truncation", null),
                max_length: all_kwargs.pop("max_length", null),
                pad_to_multiple_of: all_kwargs.get<int?>("pad_to_multiple_of"),
                verbose: all_kwargs.get("verbose", true),
                kwargs: kwagrs.clone()
            );

            var padding_strategy = result.Item1;
            var truncation_strategy = result.Item2;
            max_length = result.Item3;
            kwargs = result.Item4;

            dynamic encodings = null;

            if (text is not null)
            {
                // The context manager will send the inputs as normal texts and not text_target, but we shouldn't change the
                // input mode in this case.
                if (this._in_target_context_manager != true && this.hasattr("_switch_to_input_mode"))
                {
                    //this._switch_to_input_mode(); ////to do
                }

                encodings = this._encode_plus(text = text,
                        text_pair: text_pair,
                        padding_strategy: padding_strategy,
                        truncation_strategy: truncation_strategy,
                        max_length: max_length,
                        kwargs: all_kwargs.clone()
                 );
            }

            dynamic target_encodings = null;

            if (text_target is not null)
            {
                if (this.hasattr("_switch_to_target_mode"))
                {
                    //this._switch_to_target_mode(); ////to do
                }

                target_encodings = this._encode_plus(
                        text: text_target,
                        text_pair: text_pair_target,
                        padding_strategy: padding_strategy,
                        truncation_strategy: truncation_strategy,
                        max_length: max_target_length is not null ? max_target_length : max_length,
                        kwargs: all_kwargs.clone()
                    );

                // Leave back tokenizer in input mode
                if (this.hasattr("_switch_to_input_mode"))
                {
                    //this._switch_to_input_mode(); ////to do
                }
            }

            if (text_target is null)
            {
                return encodings;
            }
            else if (text is null)
            {
                return target_encodings;
            }
            else
            {
                encodings["labels"] = target_encodings["input_ids"];

                return encodings;
            }
        }

        /// <summary>
        /// Instantiate a [`~tokenization_utils_base.PreTrainedTokenizerBase`] (or a derived class) from a predefined
        /// tokenizer.
        /// </summary>
        /// <param name="pretrained_model_name_or_path"></param>
        /// <param name="init_inputs"></param>
        /// <param name="cache_dir"></param>
        /// <param name="force_download"></param>
        /// <param name="local_files_only"></param>
        /// <param name="token"></param>
        /// <param name="revision"></param>
        /// <param name="trust_remote_code"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public async Task<dynamic> from_pretrained(string pretrained_model_name_or_path, List<dynamic> init_inputs = null, string cache_dir = null,
                                              bool force_download = false, bool local_files_only = false, dynamic token = null,
                                              string revision = "main", bool trust_remote_code = false, Dictionary<string, dynamic> kwargs = null)
        {
            var proxies = kwargs.pop("proxies", null);
            var subfolder = kwargs.pop("subfolder", null);
            var from_pipeline = kwargs.pop("_from_pipeline", null);
            var from_auto_class = kwargs.pop("_from_auto", false);
            var commit_hash = kwargs.pop("_commit_hash", null);
            var gguf_file = kwargs.GetValueOrDefault("gguf_file", null);

            var user_agent = new Dictionary<string, dynamic>() { { "file_type", "tokenizer" }, { "from_auto_class", from_auto_class } };

            if (from_pipeline is not null)
            {
                user_agent["using_pipeline"] = from_pipeline;
            }

            if (constants.is_offline_mode() && !local_files_only)
            {
                LogHelper.LogInfo("Offline mode: forcing local_files_only=True");
                local_files_only = true;
            }

            var vocab_files = new Dictionary<string, dynamic>();
            var additional_files_names = new Dictionary<string, dynamic>();
            var init_configuration = new Dictionary<string, dynamic>();

            bool is_local = Directory.Exists(pretrained_model_name_or_path);
            string single_file_id = null;

            Type cls = kwargs.pop("cls");

            PreTrainedTokenizerBase clsInstance = get_toknizer(cls, kwargs);

            if (File.Exists(pretrained_model_name_or_path))
            {
                // For legacy support: allow single-file loading if:
                // 1. Only one vocab file is required, OR
                // 2. It's a fast tokenizer with tokenizer_file (which is optional), OR
                // 3. It's a GGUF file
                var vocab_files_count = clsInstance.vocab_files_names.Count;
                var has_optional_tokenizer_file = vocab_files_count > 1 && clsInstance.vocab_files_names.ContainsKey("tokenizer_file");

                if (vocab_files_count > 1 && gguf_file is null && !has_optional_tokenizer_file)
                {
                    throw new ValueError($"Calling {clsInstance.GetName()}.from_pretrained() with the path to a single file or url is not " +
                        "supported for this tokenizer. Use a model identifier or the path to a directory instead.");
                }

                string file_id = "vocab_file";

                if (pretrained_model_name_or_path.EndsWith("tokenizer.json"))
                {
                    file_id = "tokenizer_file";
                }

                vocab_files[file_id] = pretrained_model_name_or_path;
                single_file_id = file_id;
            }
            else
            {
                if (gguf_file is not null)
                {
                    vocab_files["vocab_file"] = gguf_file;
                }
                else
                {
                    // At this point pretrained_model_name_or_path is either a directory or a model identifier name
                    additional_files_names = new Dictionary<string, dynamic>()
                    {
                        {"added_tokens_file", tokenization_utils_base.ADDED_TOKENS_FILE },  // kept only for legacy
                        {"special_tokens_map_file", tokenization_utils_base.SPECIAL_TOKENS_MAP_FILE },  // kept only for legacy
                        {"tokenizer_config_file", tokenization_utils_base.TOKENIZER_CONFIG_FILE },
                        // tokenizer_file used to initialize a slow from a fast. Properly copy the `addedTokens` instead of adding in random orders
                        {"tokenizer_file", tokenization_utils_base.FULL_TOKENIZER_FILE },
                        { "chat_template_file", hub.CHAT_TEMPLATE_FILE }
                    };
                }

                foreach (var item in clsInstance.vocab_files_names)
                {
                    vocab_files[item.Key] = item.Value;
                }

                vocab_files.update(additional_files_names);

                // Check for versioned tokenizer files
                if (vocab_files.ContainsKey("tokenizer_file"))
                {
                    var fast_tokenizer_file = tokenization_utils_base.FULL_TOKENIZER_FILE;
                    var resolved_config_file = await hub.cached_file(pretrained_model_name_or_path,
                                                                    tokenization_utils_base.TOKENIZER_CONFIG_FILE,
                                                                    cache_dir: cache_dir,
                                                                    force_download: force_download,
                                                                    proxies: proxies,
                                                                    token: token,
                                                                    revision: revision,
                                                                    local_files_only: local_files_only,
                                                                    subfolder: subfolder,
                                                                    user_agent: user_agent,
                                                                    _raise_exceptions_for_missing_entries: false,
                                                                    _commit_hash: commit_hash);

                    if (resolved_config_file is not null)
                    {
                        Dictionary<string, dynamic> tokenizer_config = FileHelper.ReadFileAsJson(resolved_config_file);

                        if (tokenizer_config.ContainsKey("fast_tokenizer_files"))
                        {
                            fast_tokenizer_file = tokenization_utils_base.get_fast_tokenizer_file(tokenizer_config["fast_tokenizer_files"]);
                        }

                        commit_hash = hub.extract_commit_hash(resolved_config_file, commit_hash);
                    }

                    vocab_files["tokenizer_file"] = fast_tokenizer_file;
                }

                // This block looks for any extra chat template files
                if (is_local)
                {
                    var template_dir = Path.Combine(pretrained_model_name_or_path, hub.CHAT_TEMPLATE_DIR);

                    if (Directory.Exists(template_dir))
                    {
                        var files = new DirectoryInfo(template_dir).GetFiles("*.jinja");

                        foreach (var template_file in files)
                        {
                            var template_name = template_file.Name.RemoveSuffix(".jinja");

                            vocab_files[$"chat_template_{template_name}"] = $"{hub.CHAT_TEMPLATE_DIR}/{template_file.Name}";
                        }
                    }
                }
                else
                {
                    List<string> templates = await hub.list_repo_templates(pretrained_model_name_or_path, local_files_only: local_files_only, revision: revision, cache_dir: cache_dir, token: token);

                    for (int i = 0; i < templates.Count; i++)
                    {
                        var template = templates[i];
                        template = template.RemoveSuffix(".jinja");

                        vocab_files[$"chat_template_{template}"] = $"{hub.CHAT_TEMPLATE_DIR}/{template}.jinja";
                    }
                }
            }

            var remote_files = new List<string>();

            if (!is_local && !local_files_only)
            {
                try
                {
                    remote_files = (await hub.hf_api().list_repo_files(pretrained_model_name_or_path, revision: revision)).ToList();
                }
                catch (Exception ex)
                {

                }
            }
            else if (!string.IsNullOrEmpty(pretrained_model_name_or_path) && Directory.Exists(pretrained_model_name_or_path))
            {
                DirectoryInfo di = new DirectoryInfo(pretrained_model_name_or_path);

                remote_files = Enumerable.Concat(di.GetDirectories().Select(item => item.FullName), di.GetFiles().Select(item => item.FullName)).ToList();
            }

            if (vocab_files.ContainsKey("tokenizer_file") && !string.Join("\n", remote_files).Contains(vocab_files["tokenizer_file"] as string))
            {
                // mistral tokenizer names are different, but we can still convert them if
                // mistral common is not there
                var other_pattern = @"tekken\.json|tokenizer\.model\.*|tiktoken\.model" + string.Join("|", clsInstance.getattr<Dictionary<string, dynamic>>("VOCAB_FILES_NAMES", new Dictionary<string, dynamic>()).Keys);

                Match match = Regex.Match(string.Join("\n", remote_files), other_pattern);

                if (match.Success)
                {
                    if (vocab_files.ContainsKey("spm_file"))
                    {
                        vocab_files["spm_file"] = match.Groups[0].Value;
                    }
                    else
                    {
                        vocab_files["vocab_file"] = match.Groups[0].Value;
                    }
                }
            }

            var resolved_vocab_files = new Dictionary<string, dynamic>();

            foreach (var item in vocab_files)
            {
                var file_id = item.Key;
                var file_path = item.Value;

                if (file_path is null)
                {
                    resolved_vocab_files[file_id] = null;
                }
                else if (single_file_id == file_id)
                {
                    if (File.Exists(file_path))
                    {
                        resolved_vocab_files[file_id] = file_path;
                    }
                }
                else
                {
                    try
                    {
                        resolved_vocab_files[file_id] = await hub.cached_file(pretrained_model_name_or_path,
                                                                            file_path,
                                                                            cache_dir: cache_dir,
                                                                            force_download: force_download,
                                                                            proxies: proxies,
                                                                            local_files_only: local_files_only,
                                                                            token: token,
                                                                            user_agent: user_agent,
                                                                            revision: revision,
                                                                            subfolder: subfolder,
                                                                            _raise_exceptions_for_missing_entries: false,
                                                                            _commit_hash: commit_hash);
                    }
                    catch (OSError ex)
                    {
                        throw ex;
                    }
                    catch (Exception ex)
                    {
                        throw new OSError($"Can't load tokenizer for '{pretrained_model_name_or_path}'. If you were trying to load it from " +
                            "'https://huggingface.co/models', make sure you don't have a local directory with the same name. " +
                            "Otherwise, make sure '{pretrained_model_name_or_path}' is the correct path to a directory " +
                            $"containing all relevant files for a {this.GetName()} tokenizer.");
                    }

                    commit_hash = hub.extract_commit_hash(resolved_vocab_files[file_id], commit_hash);
                }
            }

            return this._from_pretrained(clsInstance,
                    resolved_vocab_files,
                    pretrained_model_name_or_path,
                    init_configuration,
                    init_inputs,
                    token: token,
                    cache_dir: cache_dir,
                    local_files_only: local_files_only,
                    _commit_hash: commit_hash,
                    _is_local: is_local,
                    trust_remote_code: trust_remote_code,
                    kwargs: kwargs.clone()
                 );
        }

        private dynamic _from_pretrained(PreTrainedTokenizerBase clsInstance, Dictionary<string, dynamic> resolved_vocab_files,
                                                string pretrained_model_name_or_path,
                                                Dictionary<string, dynamic> init_configuration,
                                                dynamic init_inputs,
                                                Dictionary<string, dynamic> token = null,
                                                string cache_dir = null,
                                                bool local_files_only = false,
                                                string _commit_hash = null,
                                                bool _is_local = false,
                                                bool trust_remote_code = false,
                                                Dictionary<string, dynamic> kwargs = null)
        {
            // Prepare tokenizer initialization kwargs
            // Did we saved some inputs and kwargs to reload ?
            var tokenizer_config_file = resolved_vocab_files.pop("tokenizer_config_file", null);
            Dictionary<string, dynamic> init_kwargs = null;

            if (tokenizer_config_file is not null)
            {
                init_kwargs = FileHelper.ReadFileAsJson(tokenizer_config_file);                          

                // used in the past to check if the tokenizer class matches the class in the repo
                init_kwargs.pop("tokenizer_class", null);
                var saved_init_inputs = init_kwargs.pop("init_inputs", new List<dynamic>());

                if (init_kwargs == null || init_kwargs.Count == 0)
                {
                    init_inputs = saved_init_inputs;
                }
            }
            else
            {
                init_kwargs = init_configuration;
            }

            if (resolved_vocab_files.GetValueOrDefault("tokenizer_file", null) is not null)
            {
                init_kwargs.pop("add_bos_token", null);
                init_kwargs.pop("add_eos_token", null);
            }

            // If independent chat template file(s) exist, they take priority over template entries in the tokenizer config
            var chat_templates = new Dictionary<string, dynamic>();
            var chat_template_file = resolved_vocab_files.pop("chat_template_file", null);
            var extra_chat_templates = resolved_vocab_files.Keys.Where(item => item.StartsWith("chat_template_")).ToList();

            if (chat_template_file is not null)
            {
                chat_templates["default"] = FileHelper.ReadFileAsJson(chat_template_file);
            }

            foreach (var extra_chat_template in extra_chat_templates)
            {
                var template_file = resolved_vocab_files.pop(extra_chat_template, null);

                if (template_file is null)
                {
                    continue;  // I think this should never happen, but just in case
                }

                var template_name = extra_chat_template.RemovePrefix("chat_template_");

                chat_templates[template_name] = FileHelper.ReadFileAsJson(template_file);
            }

            if (chat_templates.Count == 1 && chat_templates.ContainsKey("default"))
            {
                init_kwargs["chat_template"] = chat_templates["default"];
            }
            else if (chat_templates.Count > 0)
            {
                init_kwargs["chat_template"] = chat_templates;
            }

            if (!_is_local)
            {
                if (init_kwargs.ContainsKey("auto_map"))
                {
                    // For backward compatibility with odl format.
                    if (ObjectHelper.IsListOrTuple(init_kwargs["auto_map"]))
                    {
                        init_kwargs["auto_map"] = new Dictionary<string, dynamic>() { { "AutoTokenizer", init_kwargs["auto_map"] } };
                    }
                }
            }

            // Update with newly provided kwargs
            init_kwargs.update(kwargs);

            // V5: Convert deprecated additional_special_tokens to extra_special_tokens
            if (init_kwargs.ContainsKey("additional_special_tokens"))
            {
                init_kwargs.setdefault("extra_special_tokens", init_kwargs.pop("additional_special_tokens") as object);
            }

            // V5: Collect model-specific tokens (custom *_token keys not in standard attributes)
            var default_attrs = this.SPECIAL_TOKENS_ATTRIBUTES.ToHashSet();

            Dictionary<string, dynamic> model_specific_tokens = init_kwargs.Keys.Where(item => !default_attrs.Contains(item) && item.EndsWith("_token")
                                                                && (init_kwargs[item] is string || init_kwargs[item] is AddedToken))
                .ToDictionary(item => item, item => init_kwargs.pop(item));

            // If extra_special_tokens is a dict, merge it into model_specific_tokens
            if (ObjectHelper.IsDictionary(init_kwargs.GetValueOrDefault("extra_special_tokens")))
            {
                model_specific_tokens.update(init_kwargs.pop("extra_special_tokens") as Dictionary<string, dynamic>);
            }

            if (model_specific_tokens.Count > 0)
            {
                init_kwargs["model_specific_special_tokens"] = model_specific_tokens;
            }

            // Merge resolved_vocab_files arguments in init_kwargs.
            var added_tokens_file = resolved_vocab_files.pop("added_tokens_file", null);
            var special_tokens_map_file = resolved_vocab_files.pop("special_tokens_map_file", null);

            foreach (var item in resolved_vocab_files)
            {
                var args_name = item.Key;
                var file_path = item.Value;

                // `init_kwargs` also carries the values loaded from the (untrusted) `tokenizer_config.json`,
                // which `save_pretrained` never serializes for these vocab-file arguments. A value present
                // here therefore originates from the config and would be opened verbatim, so it could point
                // at an arbitrary location outside the repository (path traversal, CWE-22). Let the
                // repo-resolved path take precedence; only an explicit caller-provided path (in `kwargs`)
                // is allowed to override it.
                if (!kwargs.ContainsKey(args_name) || kwargs[args_name] is null)
                {
                    init_kwargs[args_name] = file_path;
                }
            }

            var tokenizer_file = resolved_vocab_files.GetValueOrDefault("tokenizer_file", null);

            init_kwargs["name_or_path"] = pretrained_model_name_or_path;
            init_kwargs["is_local"] = _is_local;
            init_kwargs["local_files_only"] = local_files_only;

            ////// Handle tokenizer serialization of added and special tokens
            Dictionary<int, AddedToken> added_tokens_decoder = new Dictionary<int, AddedToken>();
            Dictionary<string, AddedToken> added_tokens_map = new Dictionary<string, AddedToken>();

            //if we have info on the slow added tokens
            if (init_kwargs.ContainsKey("added_tokens_decoder"))
            {
                foreach (var item in init_kwargs["added_tokens_decoder"] as Dictionary<string, dynamic>)
                {
                    var idx = item.Key;
                    var tk = item.Value;                  

                    if (ObjectHelper.IsDictionary(tk))
                    {
                        var dict = tk as Dictionary<string, dynamic>;

                        tk = CreateAddedToken(dict);
                    }

                    if (tk is AddedToken)
                    {
                        added_tokens_decoder[int.Parse(idx)] = tk;
                        added_tokens_map[tk.ToString()] = tk;
                    }
                    else
                    {
                        throw new TypeError($"Found a {tk.GetType().Name} in the saved `added_tokens_decoder`, should be a dictionary or an AddedToken instance");
                    }
                }
            }
            else
            {
                // Legacy: read special_tokens_map.json and merge into init_kwargs
                if (special_tokens_map_file is not null)
                {
                    Dictionary<string, dynamic> special_tokens_map = FileHelper.ReadFileAsJson(special_tokens_map_file);

                    foreach (var item in special_tokens_map)
                    {
                        var key = item.Key;
                        var value = item.Value;
                       
                        if (kwargs.ContainsKey(key) && kwargs[key] is not null)
                        {
                            continue; // User-provided kwargs take precedence
                        }

                        if (ObjectHelper.IsDictionary(value) && key != "extra_special_tokens")
                        {
                            var dict = value as Dictionary<string, dynamic>;

                            dict.pop("special", null);

                            value = CreateAddedToken(dict, special: true);
                        }
                        else if (key == "extra_special_tokens" && ObjectHelper.IsList(value))
                        {
                            // Merge list tokens, converting dicts to AddedToken
                            var existing = init_kwargs.GetValueOrDefault("extra_special_tokens", new List<dynamic>());

                            var list = value as List<dynamic>;

                            for (int i = 0; i < list.Count; i++)
                            {
                                var tok = list[i];

                                if (ObjectHelper.IsDictionary(tok))
                                {
                                    var dict = tok as Dictionary<string, dynamic>;

                                    list[i] = CreateAddedToken(dict, special: true);
                                }
                            }

                            value = existing;
                        }

                        init_kwargs[key] = value;
                    }

                    //Convert dict extra_special_tokens to model_specific_special_tokens
                    if (ObjectHelper.IsDictionary(init_kwargs.GetValueOrDefault("extra_special_tokens")))
                    {
                        init_kwargs.setdefault("model_specific_special_tokens", new Dictionary<string, object>()).update(init_kwargs.pop("extra_special_tokens"));
                    }
                }

                // slow -> slow|fast, legacy: convert the `"added_tokens.json"` file to `added_tokens_decoder`.
                // this is for legacy purpose. We don't add the tokens after init for efficiency.
                if (added_tokens_file is not null)
                {
                    // V5: Check both named and extra special tokens
                    var special_tokens = this.SPECIAL_TOKENS_ATTRIBUTES.Where(item => init_kwargs.GetValueOrDefault(item) is not null).Select(item => init_kwargs[item]).ToHashSet();
                    var extra_special_tokens = init_kwargs.GetValueOrDefault("extra_special_tokens", new HashSet<decimal>()) as HashSet<dynamic>;

                    special_tokens.UnionWith(extra_special_tokens);

                    Dictionary<string, dynamic> added_tok_encoder = FileHelper.ReadFileAsJson(added_tokens_file);

                    foreach (var item in added_tok_encoder)
                    {
                        var str_token = item.Key;
                        var index = item.Value;

                        bool is_special = special_tokens.Contains(str_token);

                        added_tokens_decoder[index] = new AddedToken(str_token, rstrip: false, lstrip: false, normalized: !is_special, special: is_special);

                        added_tokens_map[str_token] = added_tokens_decoder[index];
                    }
                }

                // allows converting a fast -> slow: add the `tokenizer.json`'s `"added_tokens"` to the slow tokenizer
                // if `tokenizer_config.json` is `None`
                if (tokenizer_file is not null)
                {
                    var tokenizer_file_handle = FileHelper.ReadFileAsJson(tokenizer_file);
                    var added_tokens = tokenizer_file_handle.pop("added_tokens");

                    foreach (var serialized_tokens in added_tokens)
                    {
                        var idx = serialized_tokens.pop("id");
                        var dict = serialized_tokens as Dictionary<string, dynamic>;

                        added_tokens_decoder[idx] = CreateAddedToken(dict);
                        added_tokens_map[added_tokens_decoder[idx]] = added_tokens_decoder[idx];
                    }
                }
                // end legacy
            }

            // Passing AddedTokens and not strings to the class to prevent it from casting the string to a different AddedToken
            // convert {'__type': 'AddedToken', 'content': '<ent>', 'lstrip': False, 'normalized': True, ...} to AddedTokens
            init_kwargs["added_tokens_decoder"] = added_tokens_decoder;
            init_kwargs = this.convert_added_tokens(clsInstance, init_kwargs, save: false);

            // V5: Map special tokens from added_tokens_map (named tokens only)
            foreach (var key in this.SPECIAL_TOKENS_ATTRIBUTES)
            {
                if (init_kwargs.ContainsKey(key) && added_tokens_map.Count > 0 && init_kwargs[key] is not null)
                {
                    init_kwargs[key] = added_tokens_map.GetValueOrDefault(init_kwargs[key] as string, init_kwargs[key] as AddedToken);
                }
            }

            // From pretrained with the legacy fixes
            // for `tokenizers` based tokenizer, we actually want to have vocab and merges pre-extracted from whatever inputs
            // for `none` (PythonBackend) based tokenizer, we also want the vocab file / merge files not extracted.
            // for `sentencepiece` based tokenizer, we pass the sentencepiece model file directly.
            init_kwargs = this.convert_to_native_format(clsInstance, kwargs: init_kwargs);

            dynamic tokenizer = null;

            try
            {
                System.Type type = clsInstance.GetType();

                var parameters = type.GetConstructors().FirstOrDefault(item => item.GetParameters().Count() > 1).GetParameters();
                var callingParameters = new List<object>();

                foreach (ParameterInfo parameter in parameters)
                {
                    var value = init_kwargs.GetValueOrDefault(parameter.Name);

                    if (parameter.Name == "kwargs")
                    {
                        callingParameters.Add(init_kwargs.clone());
                    }
                    else
                    {
                        callingParameters.Add(value is null ? ValueHelper.GetValue(parameter.DefaultValue) : value);
                    }
                }

                tokenizer = Activator.CreateInstance(type, callingParameters.ToArray());
            }
            catch (Exception ex)
            {
                throw ex;
            }

            return tokenizer;
        }

        public virtual Dictionary<string, dynamic> convert_to_native_format(PreTrainedTokenizerBase cls, bool trust_remote_code = false, Dictionary<string, dynamic> kwargs = null)
        {
            return kwargs;
        }

        public static AddedToken CreateAddedToken(Dictionary<string, dynamic> dict, bool? special = false)
        {
            return new AddedToken(content: dict.GetValueOrDefault("content"),
                             single_word: dict.GetValueOrDefault("single_word", false),
                             lstrip: dict.GetValueOrDefault("lstrip", false),
                             rstrip: dict.GetValueOrDefault("rstrip", false),
                             special: special.HasValue ? special : dict.GetValueOrDefault("special", false),
                             normalized: dict.GetValueOrDefault("normalized", null));
        }

        public int add_tokens(dynamic new_tokens, bool special_tokens = false)
        {
            if (new_tokens is null)
            {
                return 0;
            }

            if (!ObjectHelper.IsListOrTuple(new_tokens))
            {
                new_tokens = new List<dynamic>() { new_tokens };
            }

            return this._add_tokens(new_tokens, special_tokens: special_tokens);
        }

        protected virtual int _add_tokens(List<dynamic> new_tokens, bool special_tokens = false)
        {
            throw new NotFiniteNumberException();
        }

        public virtual Dictionary<string, int> getVocab()
        {
            throw new NotFiniteNumberException();
        }

        /// <summary>
        /// Adds new model-specific special tokens (e.g., for multimodal models).
        /// 
        /// These tokens are added to the named special tokens map and will be saved in tokenizer config.
        /// For example: if the model tokenizer is multimodal, we can support special image or audio tokens.
        /// </summary>
        /// <param name="special_tokens"></param>
        private void _set_model_specific_special_tokens(Dictionary<string, dynamic> special_tokens)
        {
            this.SPECIAL_TOKENS_ATTRIBUTES = Enumerable.Concat(this.SPECIAL_TOKENS_ATTRIBUTES, special_tokens.Keys.ToArray()).ToArray();

            foreach (var item in special_tokens)
            {
                var key = item.Key;
                var value = item.Value;

                if (value is string || value is AddedToken)
                {
                    this._special_tokens_map[key] = value is string? new AddedToken(value): value;
                }
                else
                {
                    throw new TypeError($"Special token {key} has to be either str or AddedToken but got: {value.GetType().Name}");
                }
            }
        }

        public dynamic convert_added_tokens(PreTrainedTokenizerBase cls, dynamic obj, bool save = false, bool add_type_field = true)
        {
            if (ObjectHelper.IsDictionary(obj))
            {
                var dict = obj as Dictionary<string, dynamic>;

                if (dict != null && dict.ContainsKey("__type") && dict["__type"] is AddedToken)
                {
                    obj.pop("__type");

                    return CreateAddedToken(dict);
                }
            }

            if (obj is AddedToken && save)
            {
                if (add_type_field)
                {
                    obj["__type"] = "AddedToken";
                }
                else
                {
                    // Don't save "special" for previous tokenizers
                    obj.pop("special");
                }

                return obj;
            }
            else if (ObjectHelper.IsListOrTuple(obj))
            {
                return (obj as List<dynamic>).Select(item => this.convert_added_tokens(cls, item, save, add_type_field)).ToList();
            }
            else if (ObjectHelper.IsDictionary(obj))
            {
                if (obj is Dictionary<string, dynamic> dict)
                {
                    return dict.ToDictionary(item => item.Key, item => this.convert_added_tokens(cls, item.Value, save, add_type_field));
                }
                else if (obj is Dictionary<int, AddedToken> dict2)
                {
                    return dict2.ToDictionary(item => item.Key.ToString(), item => this.convert_added_tokens(cls, item.Value, save, add_type_field));
                }
                else if (obj is Dictionary<string, AddedToken> dict3)
                {
                    return dict3.ToDictionary(item => item.Key, item => this.convert_added_tokens(cls, item.Value, save, add_type_field));
                }
            }

            return obj;
        }

        public List<(string, string)> generate_merges(dynamic vocab, Dictionary<string, float> vocab_scores = null, IEnumerable<string> skip_tokens = null)
        {
            var skip_tokens_has = skip_tokens is not null ? skip_tokens.ToHashSet() : new HashSet<string>();
            bool reverse = vocab_scores is not null;
            vocab_scores = reverse ? vocab_scores.ToDictionary() : vocab;

            var merges = new List<(string, string, float)>();

            foreach (var item in vocab_scores)
            {
                var merge = item.Key;
                var piece_score = item.Value;

                if (skip_tokens_has.Contains(merge))
                {
                    continue;
                }

                foreach (var index in RangeHelper.GetRange(1, merge.Length))
                {
                    var piece_l = merge.Substring(0, index);
                    var piece_r = merge.Substring(index);

                    if (skip_tokens.Contains(piece_l) || skip_tokens.Contains(piece_r))
                    {
                        continue;
                    }

                    var local = new List<(string, string, float)>();

                    if (vocab.ContainsKey(piece_l) && vocab.ContainsKey(piece_r)) ////to do
                    {
                        local.Add((piece_l, piece_r, piece_score));
                    }

                    local = local.OrderBy(item => (vocab[item.Item1], vocab[item.Item2])).ToList(); ////to do                    

                    merges.AddRange(local);
                }
            }

            var merges_sorted = reverse ? merges.OrderByDescending(item => (item.Item3, item.Item1, item.Item2))
                : merges.OrderBy(item => (item.Item3, item.Item1, item.Item2));

            return merges.Select(item => (item.Item1, item.Item2)).ToList();
        }

        /// <summary>
        /// Decode token ids to string.
        /// </summary>
        /// <param name="token_ids"></param>
        /// <param name="skip_special_tokens"></param>
        /// <param name="clean_up_tokenization_spaces"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        /// <exception cref="NotImplementedException"></exception>
        protected virtual dynamic _decode(List<int> token_ids, bool skip_special_tokens = false, bool? clean_up_tokenization_spaces = null, Dictionary<string, dynamic> kwargs = null)
        {
            throw new NotImplementedException();
        }

        /// <summary>
        /// Converts a sequence of ids into a string, or a list of sequences into a list of strings,
        /// using the tokenizer and vocabulary with options to remove special tokens and clean up
        /// tokenization spaces.
        /// 
        /// Similar to doing `this.convert_tokens_to_string(this.convert_ids_to_tokens(token_ids))`.
        /// </summary>
        /// <param name="token_ids"></param>
        /// <param name="skip_special_tokens"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public virtual List<dynamic> decode(dynamic token_ids, bool skip_special_tokens = false, bool output_char_offsets = false, Dictionary<string, dynamic> kwargs = null)
        {
            // Convert inputs to python lists
            token_ids = generic.to_py_obj(token_ids);

            // If we received batched input, decode each sequence
            if (ObjectHelper.IsListOrTuple(token_ids) && LengthHelper.GetLength(token_ids) > 0 && ObjectHelper.IsListOrTuple(token_ids[0]))
            {
                var clean_up_tokenization_spaces = kwargs.pop("clean_up_tokenization_spaces", null);

                List<List<int>> ids = token_ids as List<List<int>>;

                return ids.Select(seq => this._decode(token_ids: seq, skip_special_tokens: skip_special_tokens, clean_up_tokenization_spaces: clean_up_tokenization_spaces, kwargs: kwargs.clone()) as dynamic).ToList();
            }

            List<int> tokenIds = new List<int>();

            if (token_ids is Array)
            {
                foreach (var id in token_ids)
                {
                    tokenIds.Add((int)id);
                }
            }

            return new List<dynamic>() { this._decode(token_ids: tokenIds, skip_special_tokens: skip_special_tokens, kwargs: kwargs?.clone()) };
        }

        /// <summary>
        /// Converts a token string (or a sequence of tokens) in a single integer id (or a sequence of ids), using the vocabulary.
        /// </summary>
        /// <param name="tokens"></param>
        /// <returns></returns>
        public virtual List<int> convert_tokens_to_ids(List<string> tokens)
        {
            return tokens.Select(token => (int)this._convert_token_to_id_with_added_voc(token)).ToList();
        }

        /// <summary>
        /// Converts a single index or a sequence of indices in a token or a sequence of tokens, using the vocabulary and
        /// added tokens.
        /// </summary>
        /// <param name="ids"></param>
        /// <param name="skip_special_tokens"></param>
        /// <param name=""></param>
        /// <returns></returns>
        public virtual List<string> convert_ids_to_tokens(List<int> ids, bool skip_special_tokens = false)
        {
            throw new NotImplementedException();
        }

        protected virtual int _convert_token_to_id_with_added_voc(string token)
        {
            throw new NotImplementedException();
        }

        /// <summary>
        /// Clean up tokenization spaces in a given text.
        /// This method is mostly for remote code support.
        /// </summary>
        /// <param name="text"></param>
        /// <returns></returns>
        protected string clean_up_tokenization(string text)
        {
            text = text.Replace(" .", ".")
                    .Replace(" ?", "?")
                    .Replace(" !", "!")
                    .Replace(" ,", ",")
                    .Replace(" ' ", "'")
                    .Replace(" n't", "n't")
                    .Replace(" 'm", "'m")
                    .Replace(" 's", "'s")
                    .Replace(" 've", "'ve")
                    .Replace(" 're", "'re");

            return text;
        }

        /// <summary>
        /// Convert a list of lists of token ids into a list of strings by calling decode.
        /// 
        /// </summary>
        /// <param name="sequences"></param>
        /// <param name="clean_up_tokenization_spaces"></param>
        /// <param name="output_char_offsets"></param>
        /// <param name="output_word_offsets"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>

        public virtual dynamic batch_decode(List<dynamic> sequences, bool skip_special_tokens = false, bool? clean_up_tokenization_spaces = null, bool output_char_offsets = false, Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();
            kwargs["clean_up_tokenization_spaces"] = clean_up_tokenization_spaces;

            // Forward to decode() which now handles batched input natively
            var result = this.decode(token_ids: sequences, skip_special_tokens: skip_special_tokens, kwargs: kwargs);

            return result;
        }

        /// <summary>
        /// Pad a single encoded input or a batch of encoded inputs up to predefined length or to the max sequence length
        /// in the batch.
        /// </summary>
        /// <param name="encoded_inputs"></param>
        /// <param name="padding"></param>
        /// <param name="max_length"></param>
        /// <param name="pad_to_multiple_of"></param>
        /// <param name="padding_side"></param>
        /// <param name="return_attention_mask"></param>
        /// <param name="return_tensors"></param>
        /// <param name="verbose"></param>
        /// <returns></returns>
        public virtual BatchEncoding pad(dynamic encoded_inputs, dynamic padding = null, BigInteger? max_length = null, int? pad_to_multiple_of = null, string padding_side = null,
                                         bool? return_attention_mask = null, string return_tensors = null, bool verbose = true)
        {
            padding ??= true;

            // If we have a list of dicts, let's convert it in a dict of lists
            // We do this to allow using this method as a collate_fn function in PyTorch Dataloader
            if (ObjectHelper.IsListOrTuple(encoded_inputs) && LengthHelper.GetLength(encoded_inputs) > 0 && encoded_inputs[0] is BatchEncoding)
            {
                // Call .keys() explicitly for compatibility with TensorDict and other Mapping subclasses

                encoded_inputs = (encoded_inputs[0].Keys as IEnumerable<string>).ToDictionary(key => key, key => (encoded_inputs as List<dynamic>).Select(example => example[key]).ToList());
            }

            // Pop 4D nested-list attention masks and stack
            // them at the end to avoid slow `to_py_obj`
            dynamic preserved_attention_mask = null;

            if (encoded_inputs.ContainsKey("attention_mask"))
            {
                var mask = encoded_inputs["attention_mask"];

                if (ObjectHelper.IsList(mask) && LengthHelper.GetLength(mask) > 0 && mask[0].getattr<int>("ndim", 0) > 0)
                {
                    preserved_attention_mask = encoded_inputs.pop("attention_mask");
                }
            }

            // The model's main input name, usually `input_ids`, has been passed for padding
            if (!encoded_inputs.ContainsKey(this.model_input_names[0]))
            {
                throw new ValueError("You should supply an encoding or a list of encodings to this method " +
                    $"that includes {this.model_input_names[0].ToFridenlyString()}, but you provided {encoded_inputs.Keys.ToFridenlyString()}");
            }

            var required_input = encoded_inputs[this.model_input_names[0]];
            dynamic first_element = null;

            if (required_input is null || (ObjectHelper.IsListOrTuple(required_input) || required_input is Array) && LengthHelper.GetLength(required_input) == 0)
            {
                // first_element might be an empty list/tuple in some edge cases so we grab the first non empty element.
                foreach (var item in required_input)
                {
                    if (LengthHelper.GetLength(item) > 0)
                    {
                        first_element = item[0];

                        break;
                    }
                }
            }

            // At this state, if `first_element` is still a list/tuple, it's an empty one so there is nothing to do.
            if (!(first_element is int || ObjectHelper.IsListOrTuple(first_element)))
            {
                if (generic.is_torch_tensor(first_element))
                {
                    return_tensors = return_tensors is null ? "pt" : return_tensors;
                }
                else if (first_element is NDArray)
                {
                    return_tensors = return_tensors is null ? "np" : return_tensors;
                }
                else
                {
                    throw new ValueError($"type of {first_element} unknown: {first_element.GetName()}. " +
                        "Should be one of a python, numpy, or pytorch object.");
                }

                foreach (var item in encoded_inputs)
                {
                    var key = item.Key;
                    var value = item.Value;

                    encoded_inputs[key] = generic.to_py_obj(value);
                }
            }

            // Convert padding_strategy in PaddingStrategy
            var result = this._get_padding_truncation_strategies(padding: padding, max_length: max_length, verbose: verbose);

            var padding_strategy = result.Item1;
            max_length = result.Item3;

            required_input = encoded_inputs[this.model_input_names[0]];

            if (required_input is not null && !ObjectHelper.IsListOrTuple(required_input[0]))
            {
                encoded_inputs = this._pad(
                        encoded_inputs,
                        max_length: max_length,
                        padding_strategy: padding_strategy,
                        pad_to_multiple_of: pad_to_multiple_of,
                        padding_side: padding_side,
                        return_attention_mask: return_attention_mask
                );

                return new BatchEncoding(encoded_inputs, tensor_type: return_tensors);
            }

            var batch_size = LengthHelper.GetLength(required_input);

            if (padding_strategy == Model.PaddingStrategy.LONGEST)
            {
                max_length = (required_input as List<dynamic>).Select(inputs => LengthHelper.GetLength(inputs)).Max(); ////to do
                padding_strategy = Model.PaddingStrategy.MAX_LENGTH;
            }

            var batch_outputs = new Dictionary<string, dynamic>();

            foreach (var i in RangeHelper.GetRange(batch_size))
            {
                var inputs = (encoded_inputs as Dictionary<string, dynamic>).ToDictionary(item => item.Key, item => item.Value[i]);

                var outputs = this._pad(
                    inputs,
                    max_length: max_length,
                    padding_strategy: padding_strategy,
                    pad_to_multiple_of: pad_to_multiple_of,
                    padding_side: padding_side,
                    return_attention_mask: return_attention_mask
                );

                foreach (var item in outputs)
                {
                    var key = item.Key;
                    var value = item.Value;

                    if (!batch_outputs.ContainsKey(key))
                    {
                        batch_outputs[key] = new List<dynamic>();
                    }

                    batch_outputs[key].Add(value);
                }
            }

            if (preserved_attention_mask is not null)
            {
                var sample = preserved_attention_mask[0];

                if (generic.is_torch_tensor(sample))
                {
                    batch_outputs["attention_mask"] = torch.stack(preserved_attention_mask as IEnumerable<Tensor>);
                }
                else if (sample is NDArray)
                {
                    batch_outputs["attention_mask"] = np.stack(preserved_attention_mask as NDArray[]);
                }
                else
                {
                    batch_outputs["attention_mask"] = np.array(preserved_attention_mask);
                }
            }

            return new BatchEncoding(batch_outputs, tensor_type: return_tensors);
        }

        /// <summary>
        /// Pad encoded inputs (on left/right and up to predefined length or max length in the batch)
        /// </summary>
        /// <param name="encoded_inputs"></param>
        /// <param name="max_length"></param>
        /// <param name="padding_strategy"></param>
        /// <param name="pad_to_multiple_of"></param>
        /// <param name="padding_side"></param>
        /// <param name="return_attention_mask"></param>
        /// <returns></returns>
        private Dictionary<string, dynamic> _pad(dynamic encoded_inputs, BigInteger? max_length = null, string padding_strategy = Model.PaddingStrategy.DO_NOT_PAD,
                                                 int? pad_to_multiple_of = null, string padding_side = null, bool? return_attention_mask = null)
        {
            // Load from model defaults
            if (return_attention_mask is null)
            {
                return_attention_mask = this.model_input_names.Contains("attention_mask");
            }

            var required_input = encoded_inputs[this.model_input_names[0]];

            if (padding_strategy == Model.PaddingStrategy.LONGEST)
            {
                max_length = LengthHelper.GetLength(required_input);
            }

            if (max_length is not null && pad_to_multiple_of is not null && (max_length % pad_to_multiple_of != 0))
            {
                max_length = (long)(Math.Floor((long)max_length.Value * 1.0f / pad_to_multiple_of.Value) + 1) * pad_to_multiple_of;
            }

            var needs_to_be_padded = padding_strategy != Model.PaddingStrategy.DO_NOT_PAD && LengthHelper.GetLength(required_input) != max_length;

            // Initialize attention mask if not present.
            if (return_attention_mask == true && !encoded_inputs.ContainsKey("attention_mask"))
            {
                encoded_inputs["attention_mask"] = 1.Repeat((int)LengthHelper.GetLength(required_input)).ToList();
            }

            if (needs_to_be_padded)
            {
                var difference = max_length - LengthHelper.GetLength(required_input);
                padding_side = padding_side is not null ? padding_side : this.padding_side;

                if (padding_side == "right")
                {
                    if (return_attention_mask == true)
                    {
                        encoded_inputs["attention_mask"] = Enumerable.Concat(encoded_inputs["attention_mask"], Enumerable.Repeat(0, difference).ToArray()).ToList();
                    }

                    if (encoded_inputs.Contains("token_type_ids"))
                    {
                        encoded_inputs["token_type_ids"] = Enumerable.Concat(encoded_inputs["token_type_ids"], Enumerable.Repeat(this.pad_token_type_id, difference).ToArray()).ToList();
                    }

                    if (encoded_inputs.Contains("special_tokens_mask"))
                    {
                        encoded_inputs["special_tokens_mask"] = Enumerable.Concat(encoded_inputs["special_tokens_mask"], Enumerable.Repeat(1, difference).ToArray()).ToList();
                    }

                    encoded_inputs[this.model_input_names[0]] = Enumerable.Concat(required_input, Enumerable.Repeat(this.pad_token_id, difference)).ToList();
                }
                else if (padding_side == "left")
                {
                    if (return_attention_mask == true)
                    {
                        encoded_inputs["attention_mask"] = Enumerable.Concat(Enumerable.Repeat(0, difference).ToArray(), encoded_inputs["attention_mask"]).ToList();

                        if (encoded_inputs.Contains("token_type_ids"))
                        {
                            encoded_inputs["token_type_ids"] = Enumerable.Concat(Enumerable.Repeat(this.pad_token_type_id, difference).ToArray(), encoded_inputs["token_type_ids"]).ToList();
                        }

                        if (encoded_inputs.Contains("special_tokens_mask"))
                        {
                            encoded_inputs["special_tokens_mask"] = Enumerable.Concat(Enumerable.Repeat(1, difference).ToArray(), encoded_inputs["special_tokens_mask"]).ToList();
                        }

                        encoded_inputs[this.model_input_names[0]] = Enumerable.Concat(Enumerable.Repeat(this.pad_token_id, difference), required_input).ToList();
                    }
                }
                else
                {
                    throw new ValueError($"Invalid padding strategy:{padding_side}");
                }
            }

            return encoded_inputs;
        }

        /// <summary>
        /// Find the correct padding/truncation strategy
        /// </summary>
        /// <param name="padding"></param>
        /// <param name="truncation"></param>
        /// <param name="max_length"></param>
        /// <param name="pad_to_multiple_of"></param>
        /// <param name="verbose"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        protected (string, string, BigInteger?, Dictionary<string, dynamic>) _get_padding_truncation_strategies(dynamic padding = null, object truncation = null, BigInteger? max_length = null,
                                                 int? pad_to_multiple_of = null, bool verbose = false, Dictionary<string, dynamic> kwargs = null)
        {
            padding ??= false;

            // Backward compatibility for previous behavior:
            // If you only set max_length, it activates truncation for max_length

            if (max_length is not null && padding == false && truncation is null)
            {
                truncation = "longest_first";
            }

            string padding_strategy = null;

            // Get padding strategy
            if (padding is not false)
            {
                if (padding is true)
                {
                    if (verbose)
                    {
                        if (max_length is not null && (truncation is null || truncation is false || truncation == "do_not_truncate"))
                        {
                            LogHelper.LogWarnning("`max_length` is ignored when `padding`=`True` and there is no truncation strategy. " +
                                "To pad to max length, use `padding='max_length'`.");
                        }
                    }

                    padding_strategy = Model.PaddingStrategy.LONGEST; // Default to pad to the longest sequence in the batch
                }
                else
                {
                    padding_strategy = padding.ToString();
                }
            }
            else
            {
                padding_strategy = Model.PaddingStrategy.DO_NOT_PAD;
            }

            string truncation_strategy = null;

            // Get truncation strategy
            if (truncation is not false && truncation is not null)
            {
                if (truncation is true)
                {
                    truncation_strategy = Model.TruncationStrategy.LONGEST_FIRST; //Default to truncate the longest sequences in pairs of inputs
                }
                else
                {
                    truncation_strategy = truncation.ToString();
                }
            }
            else
            {
                truncation_strategy = Model.TruncationStrategy.DO_NOT_TRUNCATE;
            }

            // Set max length if needed
            if (max_length is null)
            {
                if (padding_strategy == Model.PaddingStrategy.MAX_LENGTH)
                {
                    if (this.model_max_length > LARGE_INTEGER)
                    {
                        padding_strategy = Model.PaddingStrategy.DO_NOT_PAD;
                    }
                    else
                    {
                        max_length = this.model_max_length;
                    }
                }

                if (truncation_strategy != Model.TruncationStrategy.DO_NOT_TRUNCATE)
                {
                    if (this.model_max_length > LARGE_INTEGER)
                    {
                        truncation_strategy = Model.TruncationStrategy.DO_NOT_TRUNCATE;
                    }
                    else
                    {
                        max_length = this.model_max_length;
                    }
                }
            }

            // Test if we have a padding token
            if (padding_strategy != Model.PaddingStrategy.DO_NOT_PAD && (this.pad_token is null || this.pad_token_id < 0))
            {
                throw new ValueError("Asking to pad but the tokenizer does not have a padding token. " +
                    "Please select a token to use as `pad_token` `(tokenizer.pad_token = tokenizer.eos_token e.g.)` " +
                    "or add a new pad token via `tokenizer.add_special_tokens({'pad_token': '[PAD]'})`.");
            }

            // Check that we will truncate to a multiple of pad_to_multiple_of if both are provided
            if (
                truncation_strategy != Model.TruncationStrategy.DO_NOT_TRUNCATE
                && padding_strategy != Model.PaddingStrategy.DO_NOT_PAD
                && pad_to_multiple_of is not null
                && max_length is not null
                && (max_length % pad_to_multiple_of != 0)
              )
            {
                throw new ValueError("Truncation and padding are both activated but " +
                    $"truncation length ({max_length}) is not a multiple of pad_to_multiple_of ({pad_to_multiple_of}).");
            }

            return (padding_strategy, truncation_strategy, max_length, kwargs);
        }

        /// <summary>
        /// Retrieve sequence ids from a token list that has no special tokens added.
        /// 
        /// For fast tokenizers, data collators call this with `already_has_special_tokens=True` to build a mask over an
        /// already-formatted sequence. In that case, we compute the mask by checking membership in `all_special_ids`
        /// </summary>
        /// <param name="token_ids_0"></param>
        /// <param name="token_ids_1"></param>
        /// <param name="already_has_special_tokens"></param>
        /// <returns></returns>
        public virtual List<int> get_special_tokens_mask(List<int> token_ids_0, List<int> token_ids_1 = null, bool already_has_special_tokens = false)
        {
            if (already_has_special_tokens)
            {
                if (token_ids_1 is not null)
                {
                    throw new ValueError("You should not supply a second sequence if the provided sequence of ids is already formatted " +
                        "with special tokens for the model.");
                }

                var special_ids = this.all_special_ids.ToHashSet();

                return token_ids_0.Select(tid => special_ids.Contains(tid) ? 1 : 0).ToList();
            }

            // Default base implementation for non-formatted sequences is not provided here.
            // Concrete tokenizer classes should override this for their specific formatting rules.
            throw new NotImplementedException($"{this.GetName()} does not implement get_special_tokens_mask for non-formatted sequences");
        }

        protected virtual BatchEncoding _encode_plus(dynamic text, dynamic text_pair, bool add_special_tokens = true,
                                                string padding_strategy = Model.PaddingStrategy.DO_NOT_PAD,
                                                string truncation_strategy = Model.TruncationStrategy.DO_NOT_TRUNCATE,
                                                BigInteger? max_length = null,
                                                int stride = 0,
                                                bool is_split_into_words = false,
                                                int? pad_to_multiple_of = null,
                                                string padding_side = null,
                                                string return_tensors = null,
                                                bool? return_token_type_ids = null,
                                                bool? return_attention_mask = null,
                                                bool return_overflowing_tokens = false,
                                                bool return_special_tokens_mask = false,
                                                bool return_offsets_mapping = false,
                                                bool return_length = false,
                                                bool verbose = true,
                                                bool split_special_tokens = false,
                                                Dictionary<string, dynamic> kwargs = null)
        {
            throw new NotImplementedException();
        }

        /// <summary>
        /// Depending on the input and internal state we might trigger a warning about a sequence that is too long for its
        /// corresponding model
        /// </summary>
        /// <param name="ids"></param>
        /// <param name="max_length"></param>
        /// <param name="verbose"></param>
        protected void _eventual_warn_about_too_long_sequence(List<int> ids, BigInteger? max_length, bool verbose)
        {
            if (max_length is null && ids.Count > this.model_max_length && verbose && this.model_max_length != 0)
            {
                if (!this.deprecation_warnings.get("sequence-length-is-longer-than-the-specified-maximum", false))
                {
                    LogHelper.LogWarnning("Token indices sequence length is longer than the specified maximum sequence length " +
                        $"for this model ({ids.Count} > {this.model_max_length}). Running this sequence through the model " +
                        "will result in indexing errors");
                }

                this.deprecation_warnings["sequence-length-is-longer-than-the-specified-maximum"] = true;
            }
        }

        protected dynamic get_flatten_sequence(dynamic sequence)
        {
            if (sequence is torch.Tensor tensor)
            {
                if (tensor.shape.Length > 1)
                {
                    return tensor.flatten();
                }
            }
            else if (sequence is NDArray nd)
            {
                if (nd.shape.Length > 1)
                {
                    return nd.flatten();
                }
            }

            return sequence;
        }

        public static PreTrainedTokenizerBase get_toknizer(Type type, Dictionary<string, dynamic> kwargs = null, bool useDefaultConstructor = true)
        {
            kwargs ??= new Dictionary<string, dynamic>();
            kwargs["cls"] = type;

            var constructors = type.GetConstructors();

            ConstructorInfo constructorInfo = null; 
            
            if(useDefaultConstructor)
            {
                constructorInfo = constructors.FirstOrDefault(item => item.GetParameters().Length == 0 || (item.GetParameters().Length == 1 && item.GetParameters().First().Name == "kwargs"));
            }
            else
            {
                constructorInfo = constructors.FirstOrDefault(item => item.GetParameters().Length > 1);
            }

            if (constructorInfo == null)
            {
                throw new Exception($"Constructor not found for {type.Name}.");
            }

            var parameters = constructorInfo.GetParameters();
            var callingParameters = new List<object>();

            foreach (ParameterInfo parameter in parameters)
            {
                var value = kwargs?.GetValueOrDefault(parameter.Name);

                if (parameter.Name == "kwargs")
                {
                    callingParameters.Add(kwargs?.clone());
                }
                else
                {
                    callingParameters.Add(value is null ? ValueHelper.GetValue(parameter.DefaultValue) : value);
                }
            }

            return (PreTrainedTokenizerBase)Activator.CreateInstance(type, callingParameters.ToArray());
        }

        protected dynamic __getattr__(string key)
        {
            // Handle _id/ _ids suffix(eg.bos_token_id->bos_token)
            var key_without_id = this.get_key_without_id(key);

            // Named special tokens (bos_token, eos_token, etc.)
            if (this.SPECIAL_TOKENS_ATTRIBUTES.Contains(key_without_id))
            {
                // Use __dict__.get to avoid recursive __getattr__ when _special_tokens_map
                // is not yet initialized (e.g. during fast tokenizer __init__)
                dynamic token_value = null;

                if (this._special_tokens_map != null)
                {
                    token_value = this._special_tokens_map.GetValueOrDefault(key_without_id);
                }

                if (token_value is null)
                {
                    if (this.verbose == true)
                    {
                        LogHelper.LogError($"Using {key}, but it is not set yet.");
                    }

                    return null;
                }

                return key != key_without_id ? this.convert_tokens_to_ids(new List<string>() { token_value.ToString() })?.FirstOrDefault() : token_value.ToString();
            }

            // Extra special tokens
            if (key_without_id == "extra_special_tokens")
            {
                var tokens = this._extra_special_tokens.Select(tok => tok.ToString() as string).ToList();

                return key != key_without_id ? this.convert_tokens_to_ids(tokens) : tokens;
            }

            return null;
        }

        protected void __setattr__(string key, dynamic value)
        {
            // Handle _id/_ids suffix (eg. bos_token_id -> bos_token)
            var key_without_id = this.get_key_without_id(key);

            // Named special tokens (bos_token, eos_token, etc.)
            if (this.SPECIAL_TOKENS_ATTRIBUTES.Contains(key_without_id))
            {
                if (key != key_without_id && value is not null)
                {
                    value = this.convert_ids_to_tokens(new List<int>() { (int)value })?.FirstOrDefault();
                }

                if (value is not null && !(value is string or AddedToken))
                {
                    throw new ValueError($"Cannot set a non-string value as the {key_without_id}");
                }

                if(this._special_tokens_map is not null)
                {
                    this._special_tokens_map[key_without_id] = value is string ? new AddedToken() { content = value } : value;
                }                

                return;
            }

            // Extra special tokens: model-specific special tokens without standard names (eg. <mask_1>)
            if (key_without_id == "extra_special_tokens")
            {
                if (key != key_without_id && value is not null && ObjectHelper.IsListOrTuple(value))
                {
                    value = (value as List<dynamic>).Select(v => this.convert_ids_to_tokens(v)).ToList();
                }

                if (!ObjectHelper.IsListOrTuple(value) && value is not null)
                {
                    throw new ValueError($"extra_special_tokens must be a list or tuple, got {value.GetName()}");
                }

                this._extra_special_tokens = value is null ? [] : value.ToList(); ////to do

                return;
            }
        }

        protected string get_key_without_id(string key)
        {
            return key.EndsWith("_ids") || key.EndsWith("_id") ? key.RemoveSuffix("_ids").RemoveSuffix("_id") : key; ;
        }

        internal virtual List<Dictionary<string, dynamic>> _get_word_offsets(List<Dictionary<string, dynamic>> offsets, string word_delimiter_char = " ")
        {
            throw new NotImplementedException();
        }
    }
}
