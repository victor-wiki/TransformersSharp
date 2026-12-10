using NumSharp;
using PhonemizerSharp;
using PhonemizerSharp.backend;
using SharpUtility.Extension;
using SharpUtility.Helper;
using TorchSharpUtility.Helper;
using TransformersSharp.Helper;
using TransformersSharp.Model;
using TransformersSharp.tokenization_utils;
using TransformersSharp.utils;

namespace TransformersSharp.models.wav2vec2_phoneme
{
    /// <summary>
    /// Constructs a Wav2Vec2PhonemeCTC tokenizer.
    /// 
    /// This tokenizer inherits from [`PreTrainedTokenizer`] which contains some of the main methods. Users should refer to
    /// the superclass for more information regarding such methods.
    /// </summary>
    public class Wav2Vec2PhonemeCTCTokenizer : PreTrainedTokenizer
    {
        private string _word_delimiter_token = null;
        private string _phone_delimiter_token = null;
        private BaseBackend _phonemizer_backend = null;

        public bool do_phonemize { get; set; }
        public string phonemizer_lang { get; set; }
        public string phonemizer_backend { get; set; }
        public Dictionary<string, dynamic> encoder { get; set; }
        public Dictionary<dynamic, string> decoder { get; set; }

        public override Dictionary<string, string> vocab_files_names => tokenization_wav2vec2_phoneme.VOCAB_FILES_NAMES;
        public List<string> model_input_names = ["input_ids", "attention_mask"];

        public string phone_delimiter_token
        {
            get
            {
                if (this._phone_delimiter_token is null)
                {
                    if (this.verbose == true)
                    {
                        LogHelper.LogError("Using phone_delimiter_token, but it is not set yet.");
                    }

                    return null;
                }

                return this._phone_delimiter_token;
            }
        }

        public int? word_delimiter_token_id
        {
            get
            {
                if (this._word_delimiter_token is null)
                {
                    return null;
                }

                return this.convert_tokens_to_ids(new List<string>() { this.word_delimiter_token })?.FirstOrDefault();
            }
        }

        public int? phone_delimiter_token_id
        {
            get
            {
                if (this._phone_delimiter_token is null)
                {
                    return null;
                }

                return this.convert_tokens_to_ids(new List<string>() { this.phone_delimiter_token })?.FirstOrDefault();
            }
            set
            {
                this._phone_delimiter_token = this.convert_tokens_to_ids(new List<string>() { value.ToString() })?.FirstOrDefault().ToString();
            }
        }

        public Wav2Vec2PhonemeCTCTokenizer(Dictionary<string, dynamic> kwargs = null) : base(kwargs) { }


        public Wav2Vec2PhonemeCTCTokenizer(string vocab_file, string bos_token = "<s>", string eos_token = "</s>", string unk_token = "<unk>",
                                            string pad_token = "<pad>", string phone_delimiter_token = " ", string word_delimiter_token = null, bool do_phonemize = true, string phonemizer_lang = "en-us",
                                            string phonemizer_backend = "espeak", Dictionary<string, dynamic> kwargs = null) : base(kwargs)
        {
            // Recover delimiters from V5 `*_token` auto-promotion; they aren't vocab tokens.
            var model_specific = kwargs.GetValueOrDefault("model_specific_special_tokens") ?? new Dictionary<string, string>() { };

            if (model_specific.ContainsKey("model_specific"))
            {
                word_delimiter_token = model_specific.pop("word_delimiter_token");
            }

            if (model_specific.ContainsKey("phone_delimiter_token"))
            {
                phone_delimiter_token = model_specific.pop("phone_delimiter_token");
            }

            if (model_specific == null || model_specific.Count == 0)
            {
                kwargs.pop("model_specific_special_tokens", null);
            }

            this._word_delimiter_token = word_delimiter_token;
            this._phone_delimiter_token = phone_delimiter_token;
            this.do_phonemize = do_phonemize;
            this.phonemizer_lang = phonemizer_lang;
            this.phonemizer_backend = phonemizer_backend;

            if (do_phonemize)
            {
                this.init_backend(this.phonemizer_lang);
            }

            this.encoder = FileHelper.ReadFileAsJson(vocab_file);
            this.decoder = this.encoder.ToDictionary(item => item.Value, item => item.Key);

            this.unk_token = unk_token;
            this.bos_token = bos_token;
            this.eos_token = eos_token;
            this.pad_token = pad_token;
            this.do_phonemize = do_phonemize;
            this.phonemizer_lang = phonemizer_lang;
            this.phonemizer_backend = phonemizer_backend;
            this.init_kwargs = kwargs;

            base.Init();

            this.init_kwargs["word_delimiter_token"] = word_delimiter_token;
            this.init_kwargs["phone_delimiter_token"] = phone_delimiter_token;
        }

        public void init_backend(string phonemizer_lang)
        {
            var type = tokenization_wav2vec2_phoneme.BACKENDS[this.phonemizer_backend];

            var parameters = type.GetConstructors().FirstOrDefault().GetParameters();

            Dictionary<string, dynamic> kwargs = new Dictionary<string, dynamic>() { { "language", phonemizer_lang }, { "language_switch", "remove-flags" } };

            var callingParameters = new List<object>();

            for (var i = 0; i < parameters.Length; i++)
            {
                var p = parameters[i];
                string name = p.Name;

                if (kwargs != null && kwargs.ContainsKey(name))
                {
                    callingParameters.Add(kwargs[name]);
                }
                else
                {
                    callingParameters.Add(p.DefaultValue ?? null);
                }
            }

            this._phonemizer_backend = Activator.CreateInstance(type, callingParameters.ToArray()) as BaseBackend;
        }

        /// <summary>
        /// Performs any necessary transformations before tokenization.
        /// 
        /// This method should pop the arguments from kwargs and return the remaining `kwargs` as well. We test the
        ///  `kwargs` at the end of the encoding process to be sure all the arguments have been used.
        /// </summary>
        /// <param name="text"></param>
        /// <param name="is_split_into_words"></param>
        /// <param name="phonemizer_lang"></param>
        /// <param name="do_phonemize"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public (string, Dictionary<string, dynamic>) prepare_for_tokenization(string text, bool is_split_into_words = false, string phonemizer_lang = null, bool? do_phonemize = null, Dictionary<string, dynamic> kwargs = null)
        {
            if (is_split_into_words)
            {
                text = " " + text;
            }

            // set whether tokenizer should phonemize or not
            if (do_phonemize is not null)
            {
                this.do_phonemize = do_phonemize.Value;
            }

            // set the correct phonemizer language
            if (phonemizer_lang is not null)
            {
                this.phonemizer_lang = phonemizer_lang;
                this.init_backend(phonemizer_lang);
            }

            return (text, new Dictionary<string, dynamic>());
        }

        /// <summary>
        /// Converts a string into a sequence of tokens (string), using the tokenizer.
        /// </summary>
        /// <param name="text"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        private List<string> _tokenize(string text, Dictionary<string, dynamic> kwargs = null)
        {
            // make sure whitespace is stripped to prevent <unk>
            text = text.Trim();

            // phonemize
            if (this.do_phonemize)
            {
                text = text.ToLower();

                // create list of phonemes
                text = this.phonemize(text, this.phonemizer_lang);
            }

            // make sure ' ' is between phonemes
            var tokens = text.Split(" ").Where(item => item.Trim() != "").ToList();

            return tokens;
        }

        public string phonemize(string text, string phonemizer_lang = null)
        {
            var word_delimiter = this.word_delimiter_token is not null ? this.word_delimiter_token + " " : "";

            if (phonemizer_lang is not null && phonemizer_lang != this.phonemizer_lang)
            {
                this.init_backend(phonemizer_lang);
            }
            else
            {
                phonemizer_lang = this.phonemizer_lang;
            }

            var separator = new Separator(phone: this.phone_delimiter_token, word: word_delimiter, syllable: "");

            var phonemes = this._phonemizer_backend.phonemize([text], separator: separator);

            var phoneme = phonemes[0].Trim();

            return phoneme;
        }

        private int? _convert_token_to_id(string token)
        {
            return this.encoder.get<int?>(token, this.encoder.get<int?>(this.unk_token));
        }

        private string _convert_id_to_token(int index)
        {
            var result = this.decoder.GetValueOrDefault(index, this.unk_token);

            return result;
        }

        /// <summary>
        /// Converts a connectionist-temporal-classification (CTC) output tokens into a single string.
        /// </summary>
        /// <param name="tokens"></param>
        /// <param name="group_tokens"></param>
        /// <param name="spaces_between_special_tokens"></param>
        /// <param name="filter_word_delimiter_token"></param>
        /// <param name="output_char_offsets"></param>
        /// <returns></returns>
        public Dictionary<string, dynamic> convert_tokens_to_string(List<string> tokens, bool group_tokens = true, bool spaces_between_special_tokens = false, bool filter_word_delimiter_token = true, bool output_char_offsets = false)
        {
            List<string> chars = null;
            List<int> char_repetitions = null;

            // group same tokens into non-repeating tokens in CTC style decoding
            if (group_tokens)
            {
                var groupedTokens = TokenHelper.GetGroupedTokens(tokens);

                chars = groupedTokens.Select(item => item.key).ToList();
                char_repetitions = groupedTokens.Select(item => item.values.Count).ToList();
            }
            else
            {
                chars = tokens;
                char_repetitions = Enumerable.Repeat(1, tokens.Count).ToList();
            }

            // filter this.pad_token which is used as CTC-blank token
            var processed_chars = chars.Where(item => item != this.pad_token.ToString());

            // also filter this.word_delimiter_token if not
            if (filter_word_delimiter_token && this.word_delimiter_token is not null)
            {
                processed_chars = processed_chars.Where(token => token != this.word_delimiter_token);
            }

            //retrieve offsets
            List<Dictionary<string, dynamic>> char_offsets = null;
            //List<Dictionary<string, dynamic>> word_offsets = null;

            if (output_char_offsets)
            {
                var word_delimiter_token_for_offsets = filter_word_delimiter_token is true ? this.word_delimiter_token : null;

                char_offsets = this._compute_offsets(char_repetitions, chars, this.pad_token, word_delimiter_token: word_delimiter_token_for_offsets);

                if (char_offsets.Count != processed_chars.Count())
                {
                    throw new ValueError($"`char_offsets`: {char_offsets} and `processed_tokens`: {processed_chars.ToFridenlyString()}" +
                        " have to be of the same length, but are: " +
                        $"`len(offsets)`: {char_offsets.Count} and `len(processed_tokens)`:" +
                        $" {processed_chars.Count()}");
                }

                // set tokens to correct processed token
                int i = 0;

                foreach (var @char in processed_chars)
                {
                    char_offsets[i]["char"] = @char;

                    i++;
                }
            }

            var @string = string.Join(" ", processed_chars).Trim();

            return new Dictionary<string, dynamic>() { { "text", @string }, { "char_offsets", char_offsets } };
        }

        private List<Dictionary<string, dynamic>> _compute_offsets(List<int> char_repetitions, List<string> chars, string ctc_token, string word_delimiter_token = null)
        {
            var end_indices = np.asarray(char_repetitions.ToArray()).cumsum();
            var start_indices = np.concatenate((np.array([0]), end_indices[":-1"]));

            var zip = chars.Zip(TorchHelper.GetInt64Array(start_indices.tolist()), (t, s) => new { t, s }).Zip(TorchHelper.GetInt64Array(end_indices.tolist()), (pair, e) => (pair.t, pair.s, e));

            var offsets = new List<Dictionary<string, dynamic>>();

            foreach (var (t, s, e) in zip)
            {
                bool canAdd = true;

                // filter out CTC token
                if (t == ctc_token.ToString())
                {
                    canAdd = false;
                }

                // filter out word delimiter token if necessary
                if (canAdd && word_delimiter_token is not null && t == word_delimiter_token)
                {
                    canAdd = false;
                }

                if (canAdd)
                {
                    offsets.Add(new Dictionary<string, dynamic>() { { "char", t }, { "start_offset", s }, { "end_offset", e } });
                }
            }

            return offsets;
        }

        protected override dynamic _decode(List<int> token_ids, bool skip_special_tokens = false, bool? clean_up_tokenization_spaces = null, Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            bool group_tokens = kwargs.get<bool>("group_tokens", true);
            bool spaces_between_special_tokens = kwargs.get<bool>("spaces_between_special_tokens", false);
            bool? output_char_offsets = kwargs.get<bool?>("output_char_offsets", false);
            bool? filter_word_delimiter_token = kwargs.get<bool?>("filter_word_delimiter_token", false);

            // Don't skip special tokens in convert_ids_to_tokens so we can handle word_delimiter_token specially;
            var filtered_tokens = this.convert_ids_to_tokens(token_ids, skip_special_tokens: false);

            var string_output = this.convert_tokens_to_string(
                filtered_tokens,
                group_tokens: group_tokens,
                spaces_between_special_tokens: spaces_between_special_tokens,
                filter_word_delimiter_token: filter_word_delimiter_token ?? false,
                output_char_offsets: output_char_offsets.Value);

            var text = string_output["text"];

            clean_up_tokenization_spaces = clean_up_tokenization_spaces is not null ? clean_up_tokenization_spaces : this.clean_up_tokenization_spaces;

            if (clean_up_tokenization_spaces == true)
            {
                text = this.clean_up_tokenization(text);
            }

            if (output_char_offsets == true)
            {
                return new Wav2Vec2CTCTokenizerOutput() { text = text, char_offsets = string_output["char_offsets"], word_offsets = string_output["word_offsets"] };
            }

            return text;
        }

        public override List<dynamic> decode(dynamic token_ids, bool skip_special_tokens = false, bool output_char_offsets = false, Dictionary<string, dynamic> kwargs = null)
        {
            bool? clean_up_tokenization_spaces = kwargs.get<bool?>("clean_up_tokenization_spaces", false);
            output_char_offsets = kwargs.get<bool>("output_char_offsets", false);

            // Convert inputs to python lists
            token_ids = generic.to_py_obj(token_ids);

            kwargs ??= new Dictionary<string, dynamic>();

            kwargs["output_char_offsets"] = output_char_offsets;

            return this._decode(token_ids: token_ids,
                    skip_special_tokens: skip_special_tokens,
                    clean_up_tokenization_spaces: clean_up_tokenization_spaces,
                    kwargs: kwargs);
        }

        public override dynamic batch_decode(List<dynamic> sequences, bool skip_special_tokens = false, bool? clean_up_tokenization_spaces = null, bool output_char_offsets = false, Dictionary<string, dynamic> kwargs = null)
        {
            var output_word_offsets = kwargs.get("output_word_offsets", false);

            kwargs["clean_up_tokenization_spaces"] = clean_up_tokenization_spaces;

            var batch_decoded = sequences.Select(seq => this.decode(this.get_flatten_sequence(seq), skip_special_tokens: skip_special_tokens, kwargs: kwargs)).ToList();

            if (output_char_offsets || output_word_offsets)
            {
                return batch_decoded[0][0] as Wav2Vec2CTCTokenizerOutput;
            }

            return batch_decoded;
        }

        public override Dictionary<string, int> getVocab()
        {
            var vocab = this.encoder.clone();
            vocab.update(this.added_tokens_encoder);

            return vocab.ToDictionary(item => item.Key, item => (int)item.Value);
        }
    }
}
