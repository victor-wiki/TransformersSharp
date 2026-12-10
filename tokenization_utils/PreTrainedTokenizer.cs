using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;
using System.Numerics;
using TokenizersSharp.core;
using TransformersSharp.Extension;
using TransformersSharp.Helper;
using TransformersSharp.tokenization;

namespace TransformersSharp.tokenization_utils
{
    /// <summary>
    /// Base class for all slow tokenizers.
    /// 
    /// Inherits from [`~tokenization_utils_base.PreTrainedTokenizerBase`].
    /// 
    /// Handle all the shared methods for tokenization and special tokens as well as methods downloading/caching/loading
    /// pretrained tokenizers as well as adding tokens to the vocabulary.
    /// 
    /// This class also contain the added tokens in a unified way on top of all tokenizers so we don't have to handle the
    /// specific vocabulary augmentation methods of the various underlying dictionary structures (BPE, sentencepiece...).
    /// </summary>
    public class PreTrainedTokenizer : PreTrainedTokenizerBase
    {
        protected string _word_delimiter_token = null;
        protected Dictionary<int, AddedToken> _added_tokens_decoder = null;
        protected Dictionary<string, int> _added_tokens_encoder = null;

        public Trie tokens_trie { get; set; }
        public int total_vocab_size { get; set; }
        public string token_type_ids_pattern { get; set; }
        public string special_tokens_pattern { get; set; }
        public bool token_type_ids_include_special_tokens { get; set; }       
        public int? cls_token_id { get { return this.__getattr__(nameof(cls_token_id)); } set { this.__setattr__(nameof(cls_token_id), value); } }
        public int? sep_token_id { get { return this.__getattr__(nameof(sep_token_id)); } set { this.__setattr__(nameof(sep_token_id), value); } }

        public Dictionary<int, AddedToken> added_tokens_decoder => this._added_tokens_decoder;

        /// <summary>
        /// Returns the sorted mapping from string to index. The added tokens encoder is cached for performance
        /// optimisation in `this._added_tokens_encoder` for the slow tokenizers.
        /// </summary>
        public Dictionary<string, dynamic> added_tokens_encoder
        {
            get
            {
                Dictionary<string, dynamic> dict = new Dictionary<string, dynamic>();

                foreach (var item in this._added_tokens_decoder.OrderBy(item => item.Key))
                {
                    dict.Add(item.Value.content, item.Key);
                }

                return dict;
            }
        }

        /// <summary>
        /// Word delimiter token. Log an error if used while not having been set.
        /// </summary>
        public string word_delimiter_token
        {
            get
            {
                if (this._word_delimiter_token is null && this.verbose == true)
                {
                    LogHelper.LogError("Using word_delimiter_token, but it is not set yet.");

                    return null;
                }

                return this._word_delimiter_token;
            }
            set { this._word_delimiter_token = value; }
        }

        public PreTrainedTokenizer(Dictionary<string, dynamic> kwargs) : base(kwargs)
        {

        }

        public override void Init()
        {
            // 1. Init the parent class
            this.tokens_trie = new Trie(null);

            // Initialize total_vocab_size early to avoid issues if get_vocab() is called early (custom tokenizers)
            this.total_vocab_size = 0;

            // 2. init `_added_tokens_decoder` if child class did not
            this._added_tokens_decoder = new Dictionary<int, AddedToken>();

            // 3. if a `added_tokens_decoder` is passed, we are loading from a saved tokenizer, we overwrite
            if (kwargs.ContainsKey("added_tokens_decoder"))
            {
                this._added_tokens_decoder.update((kwargs.pop("added_tokens_decoder") as Dictionary<int, AddedToken>) ?? new Dictionary<int, AddedToken>());
            }

            this._added_tokens_encoder = new Dictionary<string, int>();

            foreach (var item in this._added_tokens_decoder)
            {
                this._added_tokens_encoder.Add(item.Value.content, item.Key);
            }

            // 4. Token type ID configuration for dynamic mask building
            // These can be overridden by subclasses to avoid overriding create_token_type_ids_from_sequences
            this.token_type_ids_pattern = kwargs.pop("token_type_ids_pattern", "bert_style");  // "all_zeros" or "bert_style"
            this.token_type_ids_include_special_tokens = kwargs.pop("token_type_ids_include_special_tokens", true);

            // 5. Special tokens mask configuration
            // Patterns: "none", "cls_sep", "eos", "bos", "bos_eos", "cls_double_sep", "prefix_suffix"
            this.special_tokens_pattern = kwargs.pop("special_tokens_pattern", null);

            // 6. Set backend to "custom" if not already set (for direct PreTrainedTokenizer subclasses)
            if (!kwargs.ContainsKey("backend"))
            {
                kwargs["backend"] = "custom";
            }

            // 7. init the parent class
            base.Init();

            // 4. If some of the special tokens are not part of the vocab, we add them, at the end.
            // V5: the order of addition follows this.SPECIAL_TOKENS_ATTRIBUTES, then extra special tokens
            // Note: _add_tokens will automatically skip tokens that are already in the base vocab
            var tokens = this.all_special_tokens;
            this._add_tokens(tokens.ToList<dynamic>(), special_tokens: true);
        }

        /// <summary>
        /// Add a list of new tokens to the tokenizer class. If the new tokens are not in the vocabulary, they are added to
        /// it with indices starting from length of the current vocabulary. Special tokens are sometimes already in the
        /// vocab which is why they have to be handled specifically.
        /// </summary>
        /// <param name="new_tokens"></param>
        /// <param name="special_tokens"></param>
        /// <returns></returns>
        protected override int _add_tokens(List<dynamic> new_tokens, bool special_tokens = false)
        {
            var added_tokens = 0;

            if (new_tokens is null)
            {
                return added_tokens;
            }

            // TODO this is fairly slow to improve!
            var current_vocab = this.getVocab().clone();

            var new_idx = current_vocab.Count;  // only call this once, len gives the last index + 1

            for (var i = 0; i < new_tokens.Count; i++)
            {
                var token = new_tokens[i];

                if(token is null)
                {
                    continue;
                }

                if (!(token is string || token is AddedToken))
                {
                    throw new TypeError($"Token {token} is not a string but a {token.GetType().Name}.");
                }

                if (token.ToString() == "")
                {
                    continue;
                }

                if (token is string)
                {
                    if (this._added_tokens_encoder.ContainsKey(token))
                    {
                        continue;
                    }
                    else
                    {
                        // very important for fast and slow equivalence!
                        var is_special = this.all_special_tokens.Contains(token) || special_tokens;

                        token = new AddedToken(token, rstrip: false, lstrip: false, normalized: !is_special, special: is_special);
                    }
                }
                else if (special_tokens)
                {
                    // doing token.special=True changes the normalization! will fix in rust
                    // this is important and the only reason why the AddedTokens in each class are normalized by default
                    //token.__setstate__({ "special": true, "normalized": token.normalized}); ////to do
                }

                if (token is int && this._added_tokens_decoder.ContainsKey(token))
                {
                    continue;
                }

                if (!token.special && token.normalized && this.getattr("do_lower_case", false))
                {
                    // Normalize if requested
                    token.content = token.content.ToLower();
                }

                int token_index = 0;

                if (!current_vocab.ContainsKey(token.content))
                {
                    token_index = new_idx + added_tokens;
                    current_vocab[token.content] = token_index;
                    added_tokens += 1;
                }
                else
                {
                    token_index = current_vocab[token.content];
                }

                if (token.special && !this.all_special_tokens.Contains(token.ToString()))
                {
                    base._extra_special_tokens.Add(token);
                }

                // the setter automatically updates the reverse map
                this._added_tokens_decoder[token_index] = token;
                this._added_tokens_encoder[token.content] = token_index;

                if (this.verbose == true)
                {
                    LogHelper.LogInfo($"Adding {token} to the vocabulary");
                }
            }

            this._update_trie();
            this._update_total_vocab_size();

            return added_tokens;
        }

        private void _update_trie(List<string> unique_no_split_tokens = null)
        {
            foreach (var token in this._added_tokens_decoder.Values)
            {
                if (!this.tokens_trie._tokens.Contains(token.content))
                {
                    this.tokens_trie.add(token.content);
                }
            }

            foreach (var token in unique_no_split_tokens ?? new List<string>())
            {
                if (!this.tokens_trie._tokens.Contains(token))
                {
                    this.tokens_trie.add(token);
                }
            }
        }

        /// <summary>
        /// Update the size of the full vocabulary with the added tokens. Counts the `keys` and not the `values` because
        /// otherwise if there is a hole in the vocab, we will add tokenizers at a wrong index. This operation is slow and
        /// is only updated when adding tokens.
        /// </summary>
        private void _update_total_vocab_size()
        {
            this.total_vocab_size = this.getVocab().Count;
        }

        protected override dynamic _decode(List<int> token_ids, bool skip_special_tokens = false, bool? clean_up_tokenization_spaces = null, Dictionary<string, dynamic> kwargs = null)
        {
            var filtered_tokens = this.convert_ids_to_tokens(token_ids, skip_special_tokens: skip_special_tokens);

            var text = this.convert_tokens_to_string(filtered_tokens);

            // Apply tokenizer-specific cleanup if available and requested
            clean_up_tokenization_spaces = clean_up_tokenization_spaces is not null ? clean_up_tokenization_spaces : this.clean_up_tokenization_spaces;

            if (clean_up_tokenization_spaces == true)
            {
                text = this.clean_up_tokenization(text);
            }

            return text;
        }

        private string convert_tokens_to_string(List<string> tokens)
        {
            return string.Join(" ", tokens);
        }

        protected override BatchEncoding _encode_plus(dynamic text, dynamic text_pair, bool add_special_tokens = true, string padding_strategy = "do_not_pad", string truncation_strategy = "do_not_truncate", BigInteger? max_length = null, int stride = 0, bool is_split_into_words = false, int? pad_to_multiple_of = null, string padding_side = null, string return_tensors = null, bool? return_token_type_ids = null, bool? return_attention_mask = null, bool return_overflowing_tokens = false, bool return_special_tokens_mask = false, bool return_offsets_mapping = false, bool return_length = false, bool verbose = true, bool split_special_tokens = false, Dictionary<string, dynamic> kwargs = null)
        {
            // Detect batched inputs (list of sequences)
            var is_batched = ObjectHelper.IsListOrTuple(text) && (text is null && !is_split_into_words
            || (text is not null && is_split_into_words && ObjectHelper.IsListOrTuple(text[0]))
            || (text is not null && !is_split_into_words && (ObjectHelper.IsListOrTuple(text[0]) || (text[0] is string))));

            if (is_batched)
            {
                if (text_pair is not null)
                {
                    if (!ObjectHelper.IsListOrTuple(text_pair) || LengthHelper.GetLength(text_pair) != LengthHelper.GetLength(text))
                    {
                        throw new ValueError("If `text` is a batch, `text_pair` must also be a batch of the same length.");
                    }
                }

                var pairs = text_pair is not null ? text_pair : Enumerable.Repeat(null, LengthHelper.GetLength(text)).ToList();

                var batch_outputs = new Dictionary<string, dynamic>();

                foreach (var item in (text as List<dynamic>).Zip(pairs as List<dynamic>))
                {
                    var current_text = item.Item1;
                    var current_pair = item.Item2;

                    // Handle tuples/lists as sequence pairs like ("text1", "text2")
                    // For is_split_into_words=True, only tuples are treated as pairs; lists are single pretokenized sequences
                    if (ObjectHelper.IsListOrTuple(current_text) && LengthHelper.GetLength(current_text) > 0 && !(current_text[0] is int) && current_pair is null)
                    {
                        // Check if this looks like a pair: tuple/list of length 2 where elements are strings or lists/tuples
                        var is_pair = (LengthHelper.GetLength(current_text) == 2
                        && (!is_split_into_words || ObjectHelper.IsTuple(current_text))
                        && ((current_text[0] is string) || ObjectHelper.IsListOrTuple(current_text[0]))
                        && ((current_text[1] is string) || ObjectHelper.IsListOrTuple(current_text[1])));

                        if (is_pair)
                        {
                            current_text = current_text.Item1;
                            current_pair = current_text.Item2;
                        }
                        else if (LengthHelper.GetLength(current_text) == 1)
                        {
                            current_text = current_text[0];
                        }
                        else if (!is_split_into_words)
                        {
                            // Only raise error for non-pretokenized input
                            throw new ValueError($"Expected a pair of sequences, got {LengthHelper.GetLength(current_text)} sequences.");
                        }

                    }

                    var current_output = this._encode_plus(
                        text = current_text,
                        text_pair: current_pair,
                        add_special_tokens: add_special_tokens,
                        padding_strategy: Model.PaddingStrategy.DO_NOT_PAD,  // we pad in batch afterward
                        truncation_strategy: truncation_strategy,
                        max_length: max_length,
                        stride: stride,
                        is_split_into_words: is_split_into_words,
                        pad_to_multiple_of: null,  // we pad in batch afterward
                        padding_side: null,  // we pad in batch afterward
                        return_tensors: null,  // We convert the whole batch to tensors at the end
                        return_token_type_ids: return_token_type_ids,
                        return_attention_mask: false,  // we pad in batch afterward
                        return_overflowing_tokens: return_overflowing_tokens,
                        return_special_tokens_mask: return_special_tokens_mask,
                        return_length: return_length,
                        verbose: verbose,
                        kwargs: kwargs.clone()
                    );

                    foreach (var co in current_output)
                    {
                        var key = co.Item1;
                        var value = co.Item2;

                        batch_outputs.setdefault(key as string, new List<dynamic>()).Add(value);
                    }
                }

                // Remove overflow-related keys before tensor conversion if return_tensors is set
                // Slow tokenizers don't support returning these as tensors
                if (return_tensors is not null && return_overflowing_tokens == true)
                {
                    batch_outputs.pop("overflowing_tokens", null);
                    batch_outputs.pop("num_truncated_tokens", null);
                }

                batch_outputs = this.pad(
                    batch_outputs,
                    padding: padding_strategy,
                    max_length: max_length,
                    pad_to_multiple_of: pad_to_multiple_of,
                    padding_side: padding_side,
                    return_attention_mask: return_attention_mask
                );

                return new BatchEncoding(batch_outputs, tensor_type: return_tensors);
            }

            // Single sequence handling
            Func<dynamic, dynamic> get_input_ids = (text) =>
            {
                if (text is string str)
                {
                    // Normal case: tokenize string
                    return this.convert_tokens_to_ids(this.tokenize(text, kwargs: kwargs));
                }

                if (ObjectHelper.IsListOrTuple(text) && LengthHelper.GetLength(text) > 0)
                {
                    if (text[0] is int)
                    {
                        return text;
                    }

                    // Pre-tokenized strings
                    if (text[0] is string)
                    {
                        if (is_split_into_words)
                        {
                            var toks = (text as List<string>).SelectMany(word => this.tokenize(word, kwargs)).ToList();

                            return this.convert_tokens_to_ids(toks);
                        }

                        return this.convert_tokens_to_ids(text);
                    }
                }

                throw new ValueError($"Input must be a string, list of strings, or list of ints, got: {text.GetName()}");
            };

            var first_ids = get_input_ids(text);
            var second_ids = text_pair is not null ? get_input_ids(text_pair) : null;

            return this.prepare_for_model(
                    first_ids,
                    pair_ids: second_ids,
                    add_special_tokens: add_special_tokens,
                    padding: padding_strategy,
                    truncation: truncation_strategy,
                    max_length: max_length,
                    stride: stride,
                    pad_to_multiple_of: pad_to_multiple_of,
                    padding_side: padding_side,
                    return_tensors: return_tensors,
                    prepend_batch_axis: true,
                    return_attention_mask: return_attention_mask,
                    return_token_type_ids: return_token_type_ids,
                    return_overflowing_tokens: return_overflowing_tokens,
                    return_special_tokens_mask: return_special_tokens_mask,
                    return_length: return_length,
                    verbose: verbose
                );
        }

        /// <summary>
        /// Prepares a sequence of input ids so it can be used by the model. Adds special tokens, truncates, and pads.
        /// </summary>
        /// <param name="ids"></param>
        /// <param name="pair_ids"></param>
        /// <param name="add_special_tokens"></param>
        /// <param name="padding"></param>
        /// <param name="truncation"></param>
        /// <param name="max_length"></param>
        /// <param name="stride"></param>
        /// <param name="pad_to_multiple_of"></param>
        /// <param name="padding_side"></param>
        /// <param name="return_tensors"></param>
        /// <param name="return_token_type_ids"></param>
        /// <param name="return_attention_mask"></param>
        /// <param name="return_overflowing_tokens"></param>
        /// <param name="return_special_tokens_mask"></param>
        /// <param name="return_length"></param>
        /// <param name="verbose"></param>
        /// <param name="prepend_batch_axis"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public BatchEncoding prepare_for_model(List<int> ids,
                                                List<int> pair_ids = null,
                                                bool add_special_tokens = true,
                                                dynamic padding = null,
                                                dynamic truncation = null,
                                                BigInteger? max_length = null,
                                                int stride = 0,
                                                int? pad_to_multiple_of = null,
                                                string padding_side = null,
                                                string return_tensors = null,
                                                bool? return_token_type_ids = null,
                                                bool? return_attention_mask = null,
                                                bool return_overflowing_tokens = false,
                                                bool return_special_tokens_mask = false,
                                                bool return_length = false,
                                                bool verbose = true,
                                                bool prepend_batch_axis = false,
                                                Dictionary<string, dynamic> kwargs = null)
        {
            padding ??= false;
            truncation ??= false;

            // Get padding/truncation strategies
            dynamic result = this._get_padding_truncation_strategies(
                                padding: padding,
                                truncation: truncation,
                                max_length: max_length,
                                pad_to_multiple_of: pad_to_multiple_of,
                                verbose: verbose,
                                kwargs: kwargs.clone()
                            );

            var padding_strategy = result.Item1;
            var truncation_strategy = result.Item2;
            max_length = result.Item3;

            // Validation
            if (return_overflowing_tokens && truncation_strategy == Model.TruncationStrategy.LONGEST_FIRST && pair_ids is not null)
            {
                throw new ValueError("Not possible to return overflowing tokens for pair of sequences with the " +
                    "`longest_first`. Please select another truncation strategy than `longest_first`, " +
                     "for instance `only_second` or `only_first`.");
            }

            // Defaults
            if (return_token_type_ids is null)
            {
                return_token_type_ids = this.model_input_names.Contains("token_type_ids");
            }

            if (return_attention_mask is null)
            {
                return_attention_mask = this.model_input_names.Contains("attention_mask");
            }

            // Truncation
            var pair = pair_ids is not null;
            var num_special = add_special_tokens ? this.num_special_tokens_to_add(pair: pair) : 0;
            BigInteger total_len = ids.Count + pair_ids?.Count ?? 0 + +num_special;

            var overflowing_tokens = new List<int>();

            if (truncation_strategy != Model.TruncationStrategy.DO_NOT_TRUNCATE && max_length > 0 && total_len > max_length)
            {
                result = this.truncate_sequences(
                                                    ids,
                                                    pair_ids: pair_ids,
                                                    num_tokens_to_remove: (int)(total_len - max_length),
                                                    truncation_strategy: truncation_strategy,
                                                    stride: stride
                                                );

                ids = result.Item1;
                pair_ids = result.Item2;
                overflowing_tokens = result.Item3;
            }

            List<int> sequence = null;
            List<int> token_type_ids = null;

            // Add special tokens
            if (add_special_tokens)
            {
                sequence = this.build_inputs_with_special_tokens(ids, pair_ids);
                token_type_ids = this.create_token_type_ids_from_sequences(ids, pair_ids);
            }
            else
            {
                sequence = EnumerableHelper.Concat(ids, (pair_ids.HasValue() ? pair_ids : []));
                token_type_ids = 0.Repeat(sequence.Count).ToList();
            }

            // Build output
            var encoded_inputs = new Dictionary<string, dynamic>() { { "input_ids", sequence } };

            if (return_token_type_ids == true)
            {
                encoded_inputs["token_type_ids"] = token_type_ids;
            }

            if (return_special_tokens_mask == true)
            {
                encoded_inputs["special_tokens_mask"] = add_special_tokens ? this.get_special_tokens_mask(ids, pair_ids) : 0.Repeat(sequence.Count).ToList();
            }

            if (return_overflowing_tokens && string.IsNullOrEmpty(return_tensors) && overflowing_tokens.HasValue())
            {
                encoded_inputs["overflowing_tokens"] = overflowing_tokens;
                encoded_inputs["num_truncated_tokens"] = max_length > 0 ? total_len - max_length : 0;
            }

            // Check sequence length and warn if needed
            this._eventual_warn_about_too_long_sequence(encoded_inputs["input_ids"], max_length, verbose);

            // Pad
            if (padding_strategy != Model.PaddingStrategy.DO_NOT_PAD || return_attention_mask == true)
            {
                encoded_inputs = this.pad(
                    encoded_inputs,
                    max_length: max_length,
                    padding: padding_strategy,
                    pad_to_multiple_of: pad_to_multiple_of,
                    padding_side: padding_side,
                    return_attention_mask: return_attention_mask
                );
            }

            if (return_length)
            {
                encoded_inputs["length"] = LengthHelper.GetLength(encoded_inputs["input_ids"]);
            }

            return new BatchEncoding(encoded_inputs, tensor_type: return_tensors, prepend_batch_axis: prepend_batch_axis);
        }

        /// <summary>
        /// Retrieves sequence ids from a token list that has no special tokens added. This method is called when adding
        /// special tokens using the tokenizer `prepare_for_model` or `encode_plus` methods.
        /// </summary>
        /// <param name="token_ids_0"></param>
        /// <param name="token_ids_1"></param>
        /// <param name="already_has_special_tokens"></param>
        /// <returns></returns>
        public override List<int> get_special_tokens_mask(List<int> token_ids_0, List<int> token_ids_1 = null, bool already_has_special_tokens = false)
        {
            if (already_has_special_tokens)
            {
                if (token_ids_1 is not null)
                {
                    throw new ValueError("You should not supply a second sequence if the provided sequence of " +
                        "ids is already formatted with special tokens for the model.");
                }

                return base.get_special_tokens_mask(token_ids_0: token_ids_0, token_ids_1: token_ids_1, already_has_special_tokens: true);
            }

            if (this.special_tokens_pattern == "cls_sep")
            {
                // [CLS] seq0 [SEP] or [CLS] seq0 [SEP] seq1 [SEP]
                if (token_ids_1 is null)
                {
                    return EnumerableHelper.Concat([1], 0.Repeat(token_ids_0.Count), [1]);
                }

                return EnumerableHelper.Concat([1], 0.Repeat(token_ids_0.Count), [1], 0.Repeat(token_ids_1.Count), [1]);
            }
            else if (this.special_tokens_pattern == "eos")
            {
                // seq0 [EOS] or seq0 [EOS] seq1 [EOS]
                if (token_ids_1 is null)
                {
                    return EnumerableHelper.Concat(0.Repeat(token_ids_0.Count), [1]);
                }

                return EnumerableHelper.Concat(0.Repeat(token_ids_0.Count), [1], 0.Repeat(token_ids_1.Count), [1]);
            }
            else if (this.special_tokens_pattern == "bos")
            {
                // [BOS] seq0 or [BOS] seq0 [BOS] seq1
                if (token_ids_1 is null)
                {
                    return EnumerableHelper.Concat([1], 0.Repeat(token_ids_0.Count));
                }

                return EnumerableHelper.Concat([1], 0.Repeat(token_ids_0.Count), [1], 0.Repeat(token_ids_1.Count));
            }
            else if (this.special_tokens_pattern == "bos_eos")
            {
                // [BOS] seq0 [EOS] or [BOS] seq0 [EOS] seq1 [EOS]
                if (token_ids_1 is null)
                {
                    return EnumerableHelper.Concat([1], 0.Repeat(token_ids_0.Count), [1]);
                }

                return EnumerableHelper.Concat([1], 0.Repeat(token_ids_0.Count), [1], 0.Repeat(token_ids_1.Count), [1]);
            }
            else if (this.special_tokens_pattern == "cls_double_sep")
            {
                // [CLS] seq0 [SEP] or [CLS] seq0 [SEP] [SEP] seq1 [SEP]
                if (token_ids_1 is null)
                {
                    return EnumerableHelper.Concat([1], 0.Repeat(token_ids_0.Count), [1]);
                }

                return EnumerableHelper.Concat([1], 0.Repeat(token_ids_0.Count), [1, 1], 0.Repeat(token_ids_1.Count), [1]);
            }
            else if (this.special_tokens_pattern == "prefix_suffix")
            {
                var prefix_len = this.getattr<List<int>>("prefix_tokens", []).Count;
                var suffix_len = this.getattr<List<int>>("suffix_tokens", []).Count;
                var mask = EnumerableHelper.Concat(1.Repeat(prefix_len), 0.Repeat(token_ids_0.Count));

                if (token_ids_1 is not null)
                {
                    mask.AddRange(0.Repeat(token_ids_1.Count));
                }

                mask.AddRange(1.Repeat(suffix_len));

                return mask;
            }
            else
            {
                return EnumerableHelper.Concat(0.Repeat((token_ids_1.HasValue() ? token_ids_1.Count : 0) + token_ids_0.Count));
            }
        }

        /// <summary>
        /// Create a mask from the two sequences passed to be used in a sequence-pair classification task.
        /// 
        /// This method dynamically builds the token type IDs based on the tokenizer's configuration attributes:
        /// - `token_type_ids_pattern`: Pattern to use("all_zeros" or "bert_style")
        /// - `token_type_ids_include_special_tokens`: Whether to account for special tokens in length calculation
        /// </summary>
        /// <param name="token_ids_0"></param>
        /// <param name="token_ids_1"></param>
        /// <returns></returns>
        public List<int> create_token_type_ids_from_sequences(List<int> token_ids_0, List<int> token_ids_1 = null)
        {
            int seq0_len = 0;
            int seq1_len = 0;

            // Calculate lengths - account for special tokens if configured
            if (this.token_type_ids_include_special_tokens)
            {
                // Build the full sequence to get accurate length
                if (token_ids_1 is null)
                {
                    var sequence = this.build_inputs_with_special_tokens(token_ids_0);
                    seq0_len = sequence.Count;
                    seq1_len = 0;
                }
                else
                {
                    var full_sequence = this.build_inputs_with_special_tokens(token_ids_0, token_ids_1);

                    // Approximate split - this works for most tokenizers
                    // For more complex cases, subclasses should still override
                    var seq0_with_special = this.build_inputs_with_special_tokens(token_ids_0);
                    seq0_len = seq0_with_special.Count;
                    seq1_len = full_sequence.Count - seq0_len;
                }
            }
            else
            {
                // Use raw token lengths
                seq0_len = token_ids_0.Count;
                seq1_len = token_ids_1 is not null ? token_ids_1.Count : 0;
            }

            // Build token type IDs based on pattern
            if (this.special_tokens_pattern == "prefix_suffix")
            {
                var total_len = this.getattr<List<int>>("prefix_tokens", []).Count + token_ids_0.Count;

                if (token_ids_1 is not null)
                {
                    total_len += token_ids_1.Count;
                }

                total_len += this.getattr<List<int>>("suffix_tokens", []).Count;

                return 0.Repeat(total_len).ToList();
            }

            if (this.token_type_ids_pattern == "bert_style" && token_ids_1 is not null)
            {
                // BERT-style: first sequence gets 0s, second sequence gets 1s
                return EnumerableHelper.Concat(0.Repeat(seq0_len), 1.Repeat(seq1_len)).ToList();
            }
            else
            {
                // All zeros pattern (default): everything gets 0s
                return 0.Repeat(seq0_len + seq1_len).ToList();
            }
        }

        /// <summary>
        /// Truncates sequences according to the specified strategy.
        /// </summary>
        /// <param name="ids"></param>
        /// <param name="pair_ids"></param>
        /// <param name="num_tokens_to_remove"></param>
        /// <param name="truncation_strategy"></param>
        /// <param name="stride"></param>
        /// <returns></returns>
        public (List<int>, List<int>, List<int>) truncate_sequences(List<int> ids, List<int> pair_ids = null, int num_tokens_to_remove = 0, string truncation_strategy = "longest_first", int stride = 0)
        {
            if (num_tokens_to_remove <= 0)
            {
                return (ids, pair_ids, []);
            }

            var overflowing_tokens = new List<int>();

            int window_len = 0;

            // ONLY_FIRST or LONGEST_FIRST with single sequence
            if (truncation_strategy == Model.TruncationStrategy.ONLY_FIRST || (truncation_strategy == Model.TruncationStrategy.LONGEST_FIRST && pair_ids is null))
            {
                window_len = Math.Min(ids.Count, stride + num_tokens_to_remove);

                if (this.truncation_side == "left")
                {
                    overflowing_tokens = ids.Take(window_len).ToList();
                    ids = ids.Skip(num_tokens_to_remove).ToList();
                }
                else
                {
                    overflowing_tokens = ids.TakeLast(window_len).ToList();
                    ids = ids.SkipLast(num_tokens_to_remove).ToList();
                }
            }
            // LONGEST_FIRST with pair
            else if (truncation_strategy == Model.TruncationStrategy.LONGEST_FIRST)
            {
                LogHelper.LogWarnning("Be aware, overflowing tokens are not returned for the setting you have chosen," +
                    $" i.e. sequence pairs with the '{Model.TruncationStrategy.LONGEST_FIRST}' " +
                    "truncation strategy. So the returned list will always be empty even if some " +
                    "tokens have been removed.");

                var len_ids = ids.Count;
                var len_pair = pair_ids?.Count ?? 0;

                var first_remove = Math.Min(Math.Abs(len_pair - len_ids), num_tokens_to_remove);
                var second_remove = num_tokens_to_remove - first_remove;

                int? ids_to_move = null;
                int? pair_ids_to_move = null;

                if (len_ids > len_pair)
                {
                    ids_to_move = first_remove + (int)Math.Floor(second_remove / 2.0);
                    pair_ids_to_move = second_remove - (int)Math.Floor(second_remove / 2.0);
                }
                else
                {
                    ids_to_move = (int)Math.Floor(second_remove / 2.0);
                    pair_ids_to_move = first_remove + second_remove - (int)Math.Floor(second_remove / 2.0);
                }

                if (this.truncation_side == "right")
                {
                    ids = ids_to_move > 0 ? ids.SkipLast(ids_to_move.Value).ToList() : ids;
                    pair_ids = pair_ids.HasValue() && pair_ids_to_move > 0 ? pair_ids.SkipLast(pair_ids_to_move.Value).ToList() : pair_ids;
                }
                else
                {
                    ids = ids.Skip(ids_to_move.Value).ToList();
                    pair_ids = pair_ids.HasValue() ? pair_ids.Skip(pair_ids_to_move.Value).ToList() : null;
                }
            }
            // ONLY_SECOND
            else if (truncation_strategy == Model.TruncationStrategy.ONLY_SECOND && pair_ids.HasValue())
            {
                window_len = Math.Min(pair_ids.Count, stride + num_tokens_to_remove);

                if (this.truncation_side == "right")
                {
                    overflowing_tokens = pair_ids.TakeLast(window_len).ToList();
                    pair_ids = pair_ids.SkipLast(-num_tokens_to_remove).ToList();
                }
                else
                {
                    overflowing_tokens = pair_ids.Take(window_len).ToList();
                    pair_ids = pair_ids.Skip(num_tokens_to_remove).ToList();
                }
            }

            return (ids, pair_ids, overflowing_tokens);
        }

        /// <summary>
        /// Returns the number of added tokens when encoding a sequence with special tokens.
        /// </summary>
        /// <param name="pair"></param>
        /// <returns></returns>
        public int num_special_tokens_to_add(bool pair)
        {
            var token_ids_0 = new List<int>();
            var token_ids_1 = new List<int>();

            return this.build_inputs_with_special_tokens(token_ids_0, pair ? token_ids_1 : null).Count;
        }

        /// <summary>
        /// Build model inputs from a sequence or a pair of sequences by adding special tokens.
        /// 
        /// This method dynamically builds inputs based on the tokenizer's `special_tokens_pattern`:
        /// </summary>
        /// <param name="token_ids_0"></param>
        /// <param name="token_ids_1"></param>
        /// <returns></returns>
        public List<int> build_inputs_with_special_tokens(List<int> token_ids_0, List<int> token_ids_1 = null)
        {
            if (this.special_tokens_pattern == "cls_sep")
            {
                // [CLS] seq0 [SEP] or [CLS] seq0 [SEP] seq1 [SEP]
                if (this.cls_token_id is null && this.sep_token_id is null)
                {
                    throw new ValueError("Cannot add special tokens following 'cls_sep' pattern because one or several special tokens " +
                        $"are not defined (cls_token_id={this.cls_token_id}; sep_token_id={this.sep_token_id})" +
                        "Set the required special tokens in tokenizer or update `tokenizer.special_tokens_pattern`");
                }

                if (token_ids_1 is null)
                {
                    return EnumerableHelper.Concat([this.cls_token_id ?? 0], token_ids_0, [this.sep_token_id ?? 0]);
                }

                return EnumerableHelper.Concat<int>([this.cls_token_id ?? 0], token_ids_0, [this.sep_token_id ?? 0], token_ids_1, [this.sep_token_id.Value]);
            }
            else if (this.special_tokens_pattern == "eos")
            {
                // seq0 [EOS] or seq0 [EOS] seq1 [EOS]
                if (this.eos_token_id is null)
                {
                    throw new ValueError("Cannot add special tokens following 'eos' pattern because eos token is not defined " +
                        $"(eos_token_id={this.eos_token_id})." +
                        "Set the required special tokens in tokenizer or update `tokenizer.special_tokens_pattern`");
                }

                if (token_ids_1 is null)
                {
                    return EnumerableHelper.Concat(token_ids_0, [this.eos_token_id ?? 0]);
                }

                return EnumerableHelper.Concat(token_ids_0, [this.eos_token_id ?? 0], token_ids_1, [this.eos_token_id ?? 0]);
            }
            else if (this.special_tokens_pattern == "bos")
            {
                // [BOS] seq0 or [BOS] seq0 [BOS] seq1
                if (this.bos_token_id is null)
                {
                    throw new ValueError("Cannot add special tokens following 'bos' pattern because bos token is not defined " +
                        $"(bos_token_id={this.bos_token_id})." +
                        "Set the required special tokens in tokenizer or update `tokenizer.special_tokens_pattern`");
                }

                if (token_ids_1 is null)
                {
                    return EnumerableHelper.Concat([this.bos_token_id ?? 0], token_ids_0);
                }

                return EnumerableHelper.Concat([this.bos_token_id ?? 0], token_ids_0, [this.bos_token_id ?? 0], token_ids_1);
            }
            else if (this.special_tokens_pattern == "bos_eos")
            {
                // [BOS] seq0 [EOS] or [BOS] seq0 [EOS] seq1 [EOS]
                if (this.bos_token_id is null && this.eos_token_id is null)
                {
                    throw new ValueError("Cannot add special tokens following 'bos_eos' pattern because one or several special tokens " +
                        $"are not defined (bos_token_id={this.bos_token_id}; eos_token_id={this.eos_token_id})" +
                        "Set the required special tokens in tokenizer or update `tokenizer.special_tokens_pattern`");
                }

                if (token_ids_1 is null)
                {
                    return EnumerableHelper.Concat([this.bos_token_id ?? 0], token_ids_0, [this.eos_token_id ?? 0]);
                }

                return EnumerableHelper.Concat([this.bos_token_id ?? 0], token_ids_0, [this.eos_token_id ?? 0], token_ids_1, [this.eos_token_id ?? 0]);
            }
            else if (this.special_tokens_pattern == "cls_double_sep")
            {
                // [CLS] seq0 [SEP] or [CLS] seq0 [SEP] [SEP] seq1 [SEP]
                if (this.cls_token_id is null && this.sep_token_id is null)
                {
                    throw new ValueError("Cannot add special tokens following 'cls_double_sep' pattern because one or several special tokens " +
                        $"are not defined (cls_token_id={this.cls_token_id}; sep_token_id={this.sep_token_id})" +
                        "Set the required special tokens in tokenizer or update `tokenizer.special_tokens_pattern`");
                }

                if (token_ids_1 is null)
                {
                    return EnumerableHelper.Concat([this.cls_token_id ?? 0], token_ids_0, [this.sep_token_id ?? 0]);
                }

                return EnumerableHelper.Concat(
                    [this.cls_token_id ?? 0]
                    , token_ids_0
                    , [this.sep_token_id ?? 0, this.sep_token_id ?? 0]
                    , token_ids_1
                    , [this.sep_token_id ?? 0]
                );
            }
            else if (this.special_tokens_pattern == "prefix_suffix")
            {
                var prefix_tokens = this.getattr<List<int>>("prefix_tokens", []);
                var suffix_tokens = this.getattr<List<int>>("suffix_tokens", []);

                if (token_ids_1 is null)
                {
                    return EnumerableHelper.Concat(prefix_tokens, token_ids_0, suffix_tokens);
                }

                return EnumerableHelper.Concat(prefix_tokens, token_ids_0, token_ids_1, suffix_tokens);
            }
            else  // "none" or any other value
            {
                // No special tokens
                if (token_ids_1 is null)
                {
                    return token_ids_0;
                }

                return EnumerableHelper.Concat(token_ids_0, token_ids_1);
            }
        }

        /// <summary>
        /// Converts a string into a sequence of tokens, using the tokenizer.
        /// </summary>
        /// <param name="text"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public List<string> tokenize(string text, Dictionary<string, dynamic> kwargs = null)
        {
            var split_special_tokens = kwargs.pop("split_special_tokens", this.split_special_tokens);
            (text, kwargs) = this.prepare_for_tokenization(text, kwargs: kwargs);

            if (split_special_tokens)
            {
                // Don't split on any tokens - just tokenize directly
                return this._tokenize(text);
            }

            // Split on added tokens
            var tokens = this.tokens_trie.split(text);
            var no_split_token = this._added_tokens_encoder.Keys;

            // Handle added token properties (lstrip, rstrip, single_word)
            int i = 0;
            foreach (var token in tokens)
            {
                if (no_split_token.Contains(token))
                {
                    var tok_extended = this._added_tokens_decoder.GetValueOrDefault(this._added_tokens_encoder[token]);

                    var left = i > 0 ? tokens[i - 1] : null;
                    var right = i < tokens.Count ? tokens[i + 1] : null;

                    if (tok_extended is AddedToken)
                    {
                        if (tok_extended.rstrip && right is not null)
                        {
                            tokens[i + 1] = right.TrimStart();
                        }

                        if (tok_extended.lstrip && left is not null)
                        {
                            tokens[i - 1] = left.TrimEnd();
                        }

                        if (tok_extended.single_word)
                        {
                            if (left is not null && left.LastOrDefault() != ' ')
                            {
                                tokens[i - 1] += token;
                                tokens[i] = "";
                            }
                            else if (right is not null && right[0] != ' ')
                            {
                                tokens[i + 1] = token + tokens[i + 1];
                                tokens[i] = "";
                            }
                        }
                    }
                }

                i++;
            }

            // Tokenize non-added tokens
            var result = new List<string>();
            var all_special_tokens_set = this.all_special_tokens.ToHashSet();

            foreach (var token in tokens)
            {
                if (string.IsNullOrEmpty(token))
                {
                    continue;
                }

                if (no_split_token.Contains(token) || all_special_tokens_set.Contains(token))
                {
                    result.Add(token);
                }
                else
                {
                    result.AddRange(this._tokenize(token));
                }
            }

            return result;
        }

        protected virtual List<string> _tokenize(string text, Dictionary<string, dynamic> kwargs = null)
        {
            throw new NotImplementedException();
        }

        /// <summary>
        /// Performs any necessary transformations before tokenization.
        /// 
        /// This method should pop the arguments from kwargs and return the remaining `kwargs` as well. We test the
        /// `kwargs` at the end of the encoding process to be sure all the arguments have been used.
        /// </summary>
        /// <param name="text"></param>
        /// <param name="is_split_into_words"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public virtual (string, Dictionary<string, dynamic>) prepare_for_tokenization(string text, bool is_split_into_words = false, Dictionary<string, dynamic> kwargs = null)
        {
            return (text, kwargs);
        }

        protected override int _convert_token_to_id_with_added_voc(string token)
        {
            // Use the cached `_added_tokens_encoder` dict rather than the
            // `added_tokens_encoder` property, which rebuilds and re-sorts the full
            // added-token mapping on every access. Going through the property here
            // made `convert_tokens_to_ids` O(T * N * logN) for a tokenizer with N
            // added tokens (regression from the v5 tokenizer refactor, #40936).
            if (this._added_tokens_encoder.ContainsKey(token))
            {
                return this._added_tokens_encoder[token];
            }

            return this._convert_token_to_id(token);
        }

        protected virtual int _convert_token_to_id(string token)
        {
            throw new NotImplementedException();
        }
    }
}
