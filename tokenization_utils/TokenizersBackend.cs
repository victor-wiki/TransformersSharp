using HuggingFaceHubSharp;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;
using System.Text.RegularExpressions;
using Tiktoken.Encodings;
using TokenizersSharp.core;
using TokenizersSharp.core.postProcessor;
using TokenizersSharp.core.preTokenizer;
using TokenizersSharp.Model;
using TorchSharp.Modules;
using TransformersSharp.conversion;
using TransformersSharp.Extension;
using hub = TransformersSharp.utils.hub;

namespace TransformersSharp.tokenization_utils
{
    /// <summary>
    /// Base class for all fast tokenizers (wrapping HuggingFace tokenizers library).
    /// 
    /// Handles all the shared methods for tokenization and special tokens, as well as methods for
    /// downloading/caching/loading pretrained tokenizers, as well as adding tokens to the vocabulary.
    /// 
    /// This class also contains the added tokens in a unified way on top of all tokenizers so we don't have to handle the
    /// specific vocabulary augmentation methods of the various underlying dictionary structures(BPE, sentencepiece...).
    /// </summary>
    public class TokenizersBackend : PreTrainedTokenizerBase
    {
        private bool? _add_bos_token = null;
        private bool? _add_eos_token = null;
        private bool? _should_update_post_processor = null;
        protected List<dynamic> args { get; set; }

        public override Dictionary<string, string> vocab_files_names { get; } = tokenization_utils_tokenizers.VOCAB_FILES_NAMES;
        public TokenizerModelInfo model { get; set; }
        public string vocab_file { get; set; }
        public bool? add_prefix_space { get; set; }
        public bool add_bos_token { get; set; }
        public bool add_eos_token { get; set; }
        public int? unk_token_id { get { return this.__getattr__(nameof(unk_token_id)); } set { this.__setattr__(nameof(unk_token_id), value); } }
        public Dictionary<int, AddedToken> added_tokens_decoder => this._tokenizer?.get_added_tokens_decoder();
        public Dictionary<string, int> added_tokens_encoder => this.added_tokens_decoder?.OrderBy(item => item.Key)?.ToDictionary(item => item.Value.content, item => item.Key);

        public TokenizersBackend(List<dynamic> args = null, Dictionary<string, dynamic> kwargs = null) : base(kwargs)
        {
            this.args = args;
        }

        public override void Init()
        {
            // Truncation/padding dicts extracted from tokenizer.json by convert_to_native_format
            // when a class with a custom __init__ rebuilds the backend tokenizer from scratch.
            var _json_truncation = kwargs.pop("_json_truncation", null);
            var _json_padding = kwargs.pop("_json_padding", null);

            // Precompiled SentencePiece charsmap is already used by model-specific tokenizers
            // (before calling super().__init__) and should not be stored in `init_kwargs` to keep the tokenizer  serializable.
            kwargs.pop("_spm_precompiled_charsmap", null);

            var tokenizer_object = kwargs.pop("tokenizer_object", null);
            var gguf_file = kwargs.pop("gguf_file", null);
            var fast_tokenizer_file = kwargs.pop("tokenizer_file", null);

            // Note: added_tokens_decoder is NOT popped - it's passed to super().__init__() for processing
            Dictionary<string, AddedToken> added_tokens_decoder =
                (kwargs.GetValueOrDefault("added_tokens_decoder", new Dictionary<string, dynamic>()) as Dictionary<string, dynamic>)
                .ToDictionary(item => item.Key, item => item.Value as AddedToken);

            // Store add_prefix_space before super().__init__() to ensure it's not overridden
            var add_prefix_space = kwargs.get<bool?>("add_prefix_space", null);
            var vocab_file = kwargs.get<string>("vocab_file", null);

            var vocab = kwargs.GetValueOrDefault("vocab");
            var merges = kwargs.GetValueOrDefault("merges");

            dynamic fast_tokenizer = null;

            if (tokenizer_object is not null)
            {
                fast_tokenizer = tokenizer_object.clone(); ////to do
            }
            else if (fast_tokenizer_file is not null && File.Exists(fast_tokenizer_file))
            {
                // We have a serialization from tokenizers which let us directly build the backend
                fast_tokenizer = null; // TokenizerFast.from_file(fast_tokenizer_file) ////to do
            }
            else if (gguf_file is not null)
            {
                ////to do
            }
            else if (this._tokenizer is null && vocab is not null)
            {
                // Build from vocab/merges extracted by convert_to_native_format
                if (merges is not null)
                {
                    dynamic vocab_dict = null; // vocab if isinstance(vocab, dict) else { w: i for i, (w, _) in enumerate(vocab)}; ////to do
                    fast_tokenizer = null;// TokenizerFast(BPE(vocab = vocab_dict, merges = merges, fuse_unk = True, dropout = None)); ////to do
                }
                else if (ObjectHelper.IsDictionary(vocab))
                {
                    fast_tokenizer = null;// TokenizerFast(BPE(vocab = vocab, merges = [], fuse_unk = True, dropout = None)); ////to do
                }
                else if (ObjectHelper.IsList(vocab) && vocab.Count > 0 && ObjectHelper.IsListOrTuple(vocab[0]))
                {
                    fast_tokenizer = null;// TokenizerFast(Unigram(vocab = vocab, unk_id = kwargs.get("unk_id", 0))); ////to do
                }
            }
            else if (this._tokenizer is null)
            {
                throw new ValueError("Couldn't instantiate the backend tokenizer from one of: \n" +
                                    "(1) a `tokenizers` library serialization file, \n" +
                                    "(2) a slow tokenizer instance to convert or \n" +
                                    "(3) an equivalent slow tokenizer class to instantiate and convert. \n" +
                                    "You need to have sentencepiece or tiktoken installed to convert a slow tokenizer to a fast one.");
            }

            // Only set defaults when creating TokenizersBackend from scratch
            if (fast_tokenizer_file is null && tokenizer_object is null && this._tokenizer is null)
            {
                kwargs.setdefault("bos_token", "<s>");
                kwargs.setdefault("eos_token", "</s>");
            }

            if (fast_tokenizer is not null)
            {
                this._tokenizer = fast_tokenizer;
            }

            if (this._tokenizer is null)
            {
                throw new ValueError("The backend tokenizer is not correctly initialized.");
            }

            var _truncation = kwargs.pop("tokenizer_truncation", null) ?? this._tokenizer.tokenizer?.truncation ?? _json_truncation;

            if (_truncation is not null)
            {
                //this._tokenizer.enable_truncation(_truncation); ////to do

                kwargs.setdefault("max_length", _truncation["max_length"] as object);
                kwargs.setdefault("truncation_side", _truncation["direction"] as object);
                kwargs.setdefault("stride", _truncation["stride"] as object);
                kwargs.setdefault("truncation_strategy", _truncation["strategy"] as object);
            }
            else
            {
                //this._tokenizer.no_truncation(); ////to do
            }

            var _padding = kwargs.pop("tokenizer_padding", null) ?? this._tokenizer?.tokenizer.padding ?? _json_padding;

            if (_padding is not null)
            {
                //this._tokenizer.enable_padding(_padding); ////to do

                kwargs.setdefault("pad_token", _padding["pad_token"] as object);
                kwargs.setdefault("pad_token_type_id", _padding["pad_type_id"] as object);
                kwargs.setdefault("padding_side", _padding["direction"] as object);
                kwargs.setdefault("max_length", _padding["length"] as object);
                kwargs.setdefault("pad_to_multiple_of", _padding["pad_to_multiple_of"] as object);
            }

            // Set backend to "tokenizers" if not already set
            if (!kwargs.ContainsKey("backend"))
            {
                kwargs["backend"] = "tokenizers";
            }

            var explicit_bos_eos_in_kwargs = kwargs.ContainsKey("add_bos_token") || kwargs.ContainsKey("add_eos_token");
            this._add_bos_token = kwargs.GetValueOrDefault("add_bos_token", false);
            this._add_eos_token = kwargs.GetValueOrDefault("add_eos_token", false);

            var post_processor = kwargs.pop("post_processor", null); //most reliable way to get the post-processor

            if (post_processor is not null)
            {
                this._tokenizer.post_processor = post_processor;
            }

            this._should_update_post_processor = explicit_bos_eos_in_kwargs || this._tokenizer.post_processor is null;

            //We call this after having initialized the backend tokenizer because we update it.
            base.Init();

            if (vocab_file is not null)
            {
                this.vocab_file = vocab_file;
            }

            // Ensure add_prefix_space is set correctly after parent init
            this.add_prefix_space = add_prefix_space;
            //this._tokenizer?.tokenizer.encode_special_tokens = this.split_special_tokens; ////to do

            var added_tokens_decoder_hash = this.added_tokens_decoder.Keys.ToHashSet();

            List<AddedToken> tokens_to_add = added_tokens_decoder.OrderBy(item => item.Key).Where(item => !added_tokens_decoder_hash.Contains(item.Value.GetHashCode()))
                .Select(item => item.Value).ToList();

            var encoder = Enumerable.Concat(this.added_tokens_encoder.Keys, tokens_to_add.Select(item => item.ToString())).ToList();

            // if some of the special tokens are not already in the tokenizer, add them
            // V5: Check both named special tokens and extra special tokens
            // Iterate over _special_tokens_map to preserve AddedToken properties (lstrip, rstrip, etc.)
            foreach (var special_token_value in base._special_tokens_map.Values)
            {
                if (special_token_value is null || special_token_value.content is null)
                {
                    continue;
                }

                if (!encoder.Contains(special_token_value.ToString()) && !tokens_to_add.Any(item => item.content == special_token_value.content))
                {
                    tokens_to_add.Add(special_token_value);
                }
            }

            // Also check extra special tokens
            foreach (var token in this._extra_special_tokens)
            {
                if (!encoder.Contains(token.ToString()) && !tokens_to_add.Any(item => item.ToString() == token.ToString()))
                {
                    tokens_to_add.Add(token is string ? new AddedToken() { content = token } : token);
                }
            }

            if (tokens_to_add.Count > 0)
            {
                var tokens = new List<dynamic>();

                var all_named_tokens = this._special_tokens_map.Values.Where(item => item is not null && item.content is not null)
                                       .Select(item => item.ToString()).ToList();

                for (var i = 0; i < tokens_to_add.Count; i++)
                {
                    var token = tokens_to_add[i];

                    // Ensure the special flag is set correctly for special tokens
                    if (!token.special && all_named_tokens.Contains(token.ToString()))
                    {
                        token.special = true;
                    }

                    tokens.Add(token);
                }

                if (tokens.Count > 0)
                {
                    // These tokens are from the special tokens map
                    this.add_tokens(tokens);
                }
            }

            int? vocab_size = null;

            try
            {
                vocab_size = this._tokenizer.get_vocab_size();
            }
            catch (Exception ex)
            {
                vocab_size = 0;
            }

            // Optionally patches mistral tokenizers with wrong regex
            if (vocab_size > 100000 && this._tokenizer.pre_tokenizer is not null)
            {
                kwargs.pop("tokenizer", null);

                TokenizersBackend cls = kwargs.pop("cls") as TokenizersBackend;

                this._tokenizer = this._patch_mistral_regex(cls, this._tokenizer,
                                    this.init_kwargs.GetValueOrDefault("name_or_path", null),
                                    init_kwargs: this.init_kwargs,
                                    fix_mistral_regex: kwargs.pop("fix_mistral_regex", null),
                                    kwargs: kwargs.clone());
            }

            this._should_update_post_processor = this._should_update_post_processor ?? this._tokenizer.post_processor is null;

            if (this._should_update_post_processor == true)
            {
                this.update_post_processor();
            }
        }

        /// <summary>
        /// Build a `tokenizers.Tokenizer` backend from the available serialization files (tokenizer.json, sentencepiece
        /// models, tekken.json, vocab/merges).
        /// </summary>
        /// <param name="cls"></param>
        /// <param name="trust_remote_code"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public override Dictionary<string, dynamic> convert_to_native_format(PreTrainedTokenizerBase cls, bool trust_remote_code = false, Dictionary<string, dynamic> kwargs = null)
        {
            // Preserve kwargs for possible downstream use
            var local_kwargs = kwargs.clone();

            var fast_tokenizer_file = local_kwargs.pop("tokenizer_file", null);

            dynamic merges = null;
            dynamic vocab = null;

            if (fast_tokenizer_file is not null && File.Exists(fast_tokenizer_file) && (cls.GetType() == typeof(TokenizersBackend) || cls.GetType().GetConstructors().Count() == 0 || trust_remote_code))
            {
                ////to do
            }
            else if (fast_tokenizer_file is not null && File.Exists(fast_tokenizer_file))
            {
                // we extract vocab/merges and pass decoder/pre_tokenizer/post_processor
                // from the file so the reconstructed tokenizer matches the tokenizer.json
                TokenizerInfo tokenizer_json = JsonConvert.DeserializeObject<TokenizerInfo>(File.ReadAllText(fast_tokenizer_file));

                // Build a minimal tokenizer (empty vocab/merges) to cheaply extract post_processor,
                // padding and truncation as Rust objects — avoids parsing the full vocab via from_file.
                // This optimization applies to BPE, WordPiece, and WordLevel only:
                // - Unigram (SentencePiece) requires a non-empty vocab to initialize correctly in Rust
                //   (e.g. AlbertTokenizer, CamembertTokenizer, LlamaTokenizer, T5Tokenizer); passing an
                // empty vocab causes "Unable to load vocab EmptyVocabulary". TODO: investigate if keeping
                // just the UNK token is sufficient to make Unigram work with a minimal vocab.
                // - Older tokenizer.json formats (e.g. XLNetTokenizer, DistilBertTokenizer) omit the
                //   "type" field in the "model" section, so we cannot determine the model type from JSON.
                // In both cases we fall back to the original from_file path (no performance improvement).
                string model_type = tokenizer_json.model.type;

                Tokenizer tok_from_file = null;

                if (!ArrayHelper.GetArray(null, "Unigram").Contains(model_type))
                {
                    var minimal_tokenizer_json = ObjectHelper.CloneObject<TokenizerInfo>(tokenizer_json);
                    var minimal_model = minimal_tokenizer_json.model;
                    minimal_model.vocab = new Dictionary<string, int>();

                    if (model_type == "BPE")
                    {
                        minimal_model.merges = new List<dynamic>();
                    }

                    minimal_tokenizer_json.model = minimal_model;
                    minimal_tokenizer_json.added_tokens = new List<AddedTokenInfo>();

                    tok_from_file = new Tokenizer(minimal_tokenizer_json, new TokenizerConfigInfo());
                }
                else
                {
                    TokenizerInfo tokenizerInfo = JsonConvert.DeserializeObject<TokenizerInfo>(File.ReadAllText(fast_tokenizer_file));

                    tok_from_file = new Tokenizer(tokenizerInfo, new TokenizerConfigInfo());
                }

                local_kwargs["post_processor"] = tok_from_file.post_processor;
                local_kwargs["tokenizer_padding"] = tok_from_file.tokenizer.padding;
                local_kwargs["tokenizer_truncation"] = tok_from_file.tokenizer.truncation;

                // Preserve truncation and padding baked into tokenizer.json so that classes
                // with a custom __init__ that rebuild the backend tokenizer from scratch
                // can still access these settings.
                if (tok_from_file.tokenizer.truncation is not null)
                {
                    local_kwargs["_json_truncation"] = tok_from_file.tokenizer.truncation;
                }

                if (tok_from_file.tokenizer.padding is not null)
                {
                    local_kwargs["_json_padding"] = tok_from_file.tokenizer.padding;
                }

                // Extract precompiled SentencePiece charsmap from tokenizer.json normalizer
                // when present (e.g. T5 tokenizers converted with SentencePiece >= 2.x).
                NormalizerInfo normalizer_config = tokenizer_json.normalizer;

                var normalizers = new List<NormalizerInfo>();

                if (normalizer_config is not null)
                {
                    if (normalizer_config.type == "Sequence")
                    {
                        normalizers = normalizer_config.normalizers;
                    }
                    else if (!ObjectHelper.IsList(normalizer_config))
                    {
                        normalizers = new List<NormalizerInfo>() { normalizer_config };
                    }

                    foreach (var normalizer in normalizers)
                    {
                        if (normalizer.type == "Precompiled" && normalizer.precompiled_charsmap is not null)
                        {
                            local_kwargs["_spm_precompiled_charsmap"] = Convert.FromBase64String(normalizer.precompiled_charsmap);
                            break;
                        }
                    }
                }

                vocab = tokenizer_json.model.vocab;

                if (this.model is null)
                {
                    if (ObjectHelper.IsList(vocab))
                    {
                        vocab = null; // list(map(tuple, vocab)); // TODO just for now ////to do
                    }
                }
                else if (this.model.GetType().Name == "Unigram")
                {
                    if (ObjectHelper.IsList(vocab) && vocab.Count > 0 && ObjectHelper.IsListOrTuple(vocab[0]))
                    {
                        vocab = null; // [tuple(item) for item in vocab]; ////to do
                    }
                }
                else if (this.model.GetType().Name == "WordLevel")
                {
                    vocab = null; // { token: i for i, token in enumerate(vocab)}; ////to do
                }
                else if (this.model.GetType().Name == "BPE" || this.model.GetType().Name == "WordPiece")
                {
                    if (ObjectHelper.IsList(vocab))
                    {
                        vocab = null; // { token[0] if isinstance(token, list) else token: i for i, token in enumerate(vocab)}; ////to do
                    }
                }

                local_kwargs["vocab"] = vocab;

                model_type = cls.getattr<dynamic>("model", null);

                if (tokenizer_json.model.merges.HasValue() && (model_type is not null && model_type == "BPE"))
                {
                    merges = tokenizer_json.model.merges;
                    merges = (merges as List<dynamic>).SelectMany(item => (item is string ? (item as string).Split(' ').ToList() : item as List<string>)).ToList();
                    local_kwargs["merges"] = merges;
                }

                return local_kwargs;
            }

            var vocab_file = local_kwargs.GetValueOrDefault("vocab_file");
            var merges_file = local_kwargs.GetValueOrDefault("merges_file");
            vocab = local_kwargs.GetValueOrDefault("vocab");
            merges = local_kwargs.GetValueOrDefault("merges");

            // Tekken converter (Mistral)
            if (vocab_file is string && File.Exists(vocab_file) && constants.is_tekken_vocab_filename(vocab_file))
            {
                ////to do
            }

            // SentencePiece model (with TikToken fallback)
            if (vocab_file is string && File.Exists(vocab_file) && vocab_file.EndWith(".model"))
            {
                // Unless the name is a known Tiktoken pattern, try to use SentencePiece
                if (Path.GetFileName(vocab_file) != tokenization_utils_tokenizers.TIKTOKEN_LEGACY_NAME)
                {
                    try
                    {
                        local_kwargs = this._convert_from_sentencepiece(cls, vocab_file, local_kwargs);

                        return local_kwargs;
                    }
                    catch (Exception ex)
                    {
                        LogHelper.LogWarnning($"Could not extract SentencePiece model from {vocab_file} using sentencepiece library due to" +
                            $" {ex.Message}. Falling back to TikToken extractor.");
                    }
                }

                // If the name is a known Tiktoken pattern or the SentencePiece extraction failed, use TikToken
                local_kwargs = this._convert_from_tiktoken(cls, vocab_file, local_kwargs);
                return local_kwargs;
            }

            // Fallback to standard vocab/merges files if they existed!
            if (vocab is null && vocab_file is string && File.Exists(vocab_file))
            {
                local_kwargs["vocab"] = vocab_file;
                vocab = local_kwargs["vocab"];
            }

            if (merges is null && merges_file is string && File.Exists(merges_file))
            {
                local_kwargs["merges"] = merges_file;
                merges = local_kwargs["merges"];
            }

            // Generate merges automatically when not provided for BPE tokenizers
            if (merges is null && this.model is not null && this.model.type == "BPE" && ObjectHelper.IsDictionary(vocab))
            {
                // Gather special tokens from kwargs to skip in merge generation
                Func<IEnumerable<dynamic>, List<string>> _iter_special_tokens = null;

                _iter_special_tokens = (values) =>
                {
                    var collected = new List<string>();

                    foreach (var val in values)
                    {
                        if (val is null)
                        {
                            continue;
                        }

                        if (ObjectHelper.IsListOrTuple(val))
                        {
                            collected.AddRange(_iter_special_tokens(val));
                        }
                        else
                        {
                            collected.Add(val);
                        }
                    }

                    return collected;
                };

                string[] special_tokens_keys = [
                            "pad_token",
                            "unk_token",
                            "bos_token",
                            "eos_token",
                            "sep_token",
                            "cls_token",
                            "mask_token",
                            "additional_special_tokens",
                            "extra_special_tokens",
                        ];

                var skip_tokens = new HashSet<string>();

                foreach (var key in special_tokens_keys)
                {
                    if (local_kwargs.ContainsKey(key))
                    {
                        skip_tokens.UnionWith(_iter_special_tokens([local_kwargs[key]])); ////to do
                    }
                }

                merges = generate_merges(vocab, skip_tokens: skip_tokens);

                local_kwargs["merges"] = merges;
            }

            return local_kwargs;
        }

        /// <summary>
        /// Updates the underlying post processor with the current `bos_token` and `eos_token`.
        /// </summary>
        public void update_post_processor()
        {
            var bos = this.bos_token;
            var bos_token_id = this.bos_token_id;

            if (bos is null && this.add_bos_token)
            {
                this.add_bos_token = false;
            }

            var eos = this.eos_token;
            var eos_token_id = this.eos_token_id;

            if (eos is null && this.add_eos_token)
            {
                this.add_eos_token = false;
            }

            var single = $"{(this.add_bos_token ? (bos + ":0 ") : "")}$A:0{(this.add_eos_token ? (" " + eos + ":0") : "")}";
            var pair = $"{single}{(this.add_bos_token ? (" " + bos + ":1") : "")} $B:1{(this.add_eos_token ? (" " + eos + ":1") : "")}";

            var special_tokens = new Dictionary<string, PostProcessorSpecialTokenInfo>();

            if (this.add_bos_token)
            {
                special_tokens.Add(bos, new PostProcessorSpecialTokenInfo() { id = bos, ids = [bos_token_id.Value], tokens = [bos] });
            }

            if (this.add_eos_token)
            {
                special_tokens.Add(eos, new PostProcessorSpecialTokenInfo() { id = eos, ids = [eos_token_id.Value], tokens = [eos] });
            }

            this._tokenizer.post_processor = new TemplateProcessing(new PostProcessorInfo()
            {
                single = TemplateProcessing.parseSingleOrPair(single),
                pair = TemplateProcessing.parseSingleOrPair(pair),
                special_tokens = special_tokens
            });
        }

        /// <summary>
        /// Patches mistral related tokenizers with incorrect regex if detected
        /// 1) Local file with an associated config saved next to it
        ///  >> Model type one of the mistral models (on older versions)
        /// 2) Remote models on the hub from official mistral models
        ///  >> Tags including `base_model:.*mistralai`
        /// </summary>
        /// <param name="cls"></param>
        /// <param name="tokenizer"></param>
        /// <param name="pretrained_model_name_or_path"></param>
        /// <param name="token"></param>
        /// <param name="cache_dir"></param>
        /// <param name="local_files_only"></param>
        /// <param name="_commit_hash"></param>
        /// <param name="is_local"></param>
        /// <param name="init_kwargs"></param>
        /// <param name="fix_mistral_regex"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        private async Task<dynamic> _patch_mistral_regex(TokenizersBackend cls, Tokenizer tokenizer,
                                            string pretrained_model_name_or_path,
                                            dynamic token = null,
                                            string cache_dir = null,
                                            bool local_files_only = false,
                                            string _commit_hash = null,
                                            bool is_local = false,
                                            Dictionary<string, dynamic> init_kwargs = null,
                                            bool? fix_mistral_regex = null,
                                            Dictionary<string, dynamic> kwargs = null)
        {


            Func<string, Task<bool>> is_base_mistral = async (model_id) =>
            {
                try
                {
                    var model = await hub.hf_api().model_info(model_id);
                }
                catch (Exception ex)
                {
                    return false;
                }

                if (model.tags is not null)
                {
                    if (Regex.IsMatch(string.Join("", model.tags), "base_model:.*mistralai"))
                    {
                        return true;
                    }
                }

                return false;
            };

            if (local_files_only || constants.is_offline_mode())
            {
                is_local = true;
            }

            string _config_file = null;

            if (pretrained_model_name_or_path is not null
                && (is_local || (!is_local && await is_base_mistral(pretrained_model_name_or_path))))
            {
                _config_file = await hub.cached_file(
                                    pretrained_model_name_or_path,
                                    "config.json",
                                    cache_dir: cache_dir,
                                    token: token,
                                    local_files_only: local_files_only,
                                    _raise_exceptions_for_missing_entries: false,
                                    _raise_exceptions_for_connection_errors: false,
                                    _commit_hash: _commit_hash
                                );
            }

            // Detected using a (local) mistral tokenizer
            var mistral_config_detected = false;

            if (_config_file is not null)
            {
                var _config = FileHelper.ReadFileAsJson(_config_file);

                var transformers_version = _config.GetValueOrDefault("transformers_version");
                var transformers_model_type = _config.GetValueOrDefault("model_type");

                if (transformers_version is not null)
                {
                    return tokenizer;
                }

                mistral_config_detected = true;
            }

            if (mistral_config_detected || (!is_local && await is_base_mistral(pretrained_model_name_or_path)))
            {
                // Expose the `fix_mistral_regex` flag on the tokenizer when provided, even if no correction is applied.
                if (init_kwargs is not null && init_kwargs.ContainsKey("fix_mistral_regex"))
                {
                    tokenizer.setattr("fix_mistral_regex", init_kwargs["fix_mistral_regex"] as object);
                }

                // only warn if it's not explicitly passed
                if (fix_mistral_regex is null && !tokenizer.getattr("fix_mistral_regex", false))
                {
                    tokenizer.setattr("fix_mistral_regex", false);

                    LogHelper.LogWarnning($"The tokenizer you are loading from '{pretrained_model_name_or_path}'" +
                        " with an incorrect regex pattern: https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/discussions/84#69121093e8b480e709447d5e." +
                        " This will lead to incorrect tokenization. You should set the `fix_mistral_regex=True` flag when loading this tokenizer to fix this issue.");
                }
                else if (fix_mistral_regex == true || tokenizer.getattr("fix_mistral_regex", false))
                {
                    tokenizer.setattr("fix_mistral_regex", true);

                    var split_pretokenizer = new Split(new PreTokenizerInfo()
                    {
                        pattern = new PatternInfo() { Regex = @"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+" },
                        behavior = "isolated"
                    });

                    var current_pretokenizer = tokenizer.pre_tokenizer;

                    // Check if it's already a Sequence
                    if (current_pretokenizer is TokenizersSharp.core.preTokenizer.Sequence seq)
                    {
                        // Replace the first element (the Split pattern)
                        seq.tokenizers[0] = split_pretokenizer;
                    }
                    else
                    {
                        // Replace Metaspace with ByteLevel when adding Split, as Metaspace(split=False) doesn't
                        // work correctly with the Split pre-tokenizer and causes spaces to be lost during encoding
                        if (current_pretokenizer is Metaspace)
                        {
                            current_pretokenizer = new TokenizersSharp.core.preTokenizer.ByteLevel(new PreTokenizerInfo() { add_prefix_space = false, use_regex = false });
                        }

                        // Not a Sequence, so create one with Split + current pretokenizer
                        TokenizersSharp.core.preTokenizer.Sequence sequence = new TokenizersSharp.core.preTokenizer.Sequence(new PreTokenizerInfo());
                        tokenizer.pre_tokenizer = sequence;
                        sequence.tokenizers = [split_pretokenizer, current_pretokenizer];
                    }
                }
            }

            return tokenizer;
        }

        /// <summary>
        /// Path to a vocab file and a list of extra special tokens.
        /// </summary>
        /// <param name="cls"></param>
        /// <param name="vocab_file"></param>
        /// <param name="local_kwargs"></param>
        /// <returns></returns>
        private Dictionary<string, dynamic> _convert_from_tiktoken(PreTrainedTokenizerBase cls, string vocab_file, Dictionary<string, dynamic> local_kwargs)
        {
            // `added_tokens_decoder` is a (token_id -> token) dict of tokens that may not be contiguous
            Dictionary<int, dynamic> added_tokens_decoder = new Dictionary<int, dynamic>();

            foreach (var item in (local_kwargs.GetValueOrDefault("added_tokens_decoder") ?? new Dictionary<int, dynamic>()))
            {
                var token_id = item.Key;
                var token = item.Value;

                added_tokens_decoder.Add(int.Parse(token_id), ObjectHelper.IsDictionary(token) ? token["content"] : token as string);
            }

            // `extra_special_tokens` is a list of tokens to append to the base vocabulary
            var extra_special_tokens = local_kwargs.GetValueOrDefault("extra_special_tokens");

            List<string> extra_special_tokenList = ObjectHelper.IsDictionary(extra_special_tokens) ? extra_special_tokens.Keys : extra_special_tokens;

            // Retrieve the vocab size from the vocab file
            var base_vocab_size = TikTokenConverter.load_tiktoken_bpe(vocab_file).Count;

            // If any of the tokens in `added_tokens_decoder` are not in the base vocabulary, they need to be added. To do so
            // we bake them in the `extra_special_tokens` list, with placeholder if `added_tokens_decoder` is not contiguous
            var max_added_token_id = added_tokens_decoder.Count > 0 ? added_tokens_decoder.Keys.Max() : 0;

            if (max_added_token_id >= base_vocab_size)
            {
                var new_extras = new List<dynamic>();

                foreach (var index in RangeHelper.GetRange(base_vocab_size, max_added_token_id + 1))
                {
                    new_extras.Add(added_tokens_decoder.GetValueOrDefault(index, $"<|reserved_token_{index}|>"));
                }

                var set_new_extras = new_extras.ToHashSet();

                foreach (var special_token in extra_special_tokens)
                {
                    if (!set_new_extras.Contains(special_token))
                    {
                        new_extras.Add(special_token);
                    }
                }

                extra_special_tokens = new_extras;
            }

            var converter = new TikTokenConverter(vocab_file: vocab_file, extra_special_tokens: extra_special_tokenList);

            local_kwargs["tokenizer_object"] = converter.converted();

            return local_kwargs;
        }

        private Dictionary<string, dynamic> _convert_from_sentencepiece(PreTrainedTokenizerBase cls, string vocab_file, Dictionary<string, dynamic> local_kwargs)
        {
            ////to do

            return local_kwargs;
        }

        public override Dictionary<string, int> getVocab()
        {
            return this._tokenizer.get_vocab(with_added_tokens: true);
        }

        protected override int _convert_token_to_id_with_added_voc(string token)
        {
            if (this._tokenizer is null)
            {
                return 0;
            }

            var index = this._tokenizer.token_to_id(token);

            if (index is null)
            {
                return this.unk_token_id ?? 0;
            }

            return index.Value;
        }

        protected override int _add_tokens(List<dynamic> new_tokens, bool special_tokens = false)
        {
            if (special_tokens)
            {
                return this._tokenizer.add_special_tokens(new_tokens);
            }

            return this._tokenizer.add_tokens(new_tokens);
        }

        public override List<string> convert_ids_to_tokens(List<int> ids, bool skip_special_tokens = false)
        {
            var tokens = new List<string>();

            if (this._tokenizer is null)
            {
                return tokens;
            }

            // this.all_special_ids is an @property which may be slow, so only compute it once before the loop
            var ids_to_skip = skip_special_tokens ? this.all_special_ids.ToHashSet() : [];

            foreach (var index in ids)
            {
                if (ids_to_skip.Contains(index))
                {
                    continue;
                }

                tokens.Add(this._tokenizer.id_to_token(index));
            }

            return tokens;
        }
    }
}

