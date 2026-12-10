using NumSharp;
using SharpUtility.Extension;
using SharpUtility.Helper;
using TokenizersSharp.core;
using TorchSharpUtility.Helper;
using TransformersSharp.Helper;
using TransformersSharp.Model;
using TransformersSharp.tokenization_utils;

namespace TransformersSharp.models.wav2vec2
{
    /// <summary>
    /// Constructs a Wav2Vec2CTC tokenizer.
    /// </summary>
    public class Wav2Vec2CTCTokenizer : PreTrainedTokenizer
    {
        public override Dictionary<string, string> vocab_files_names { get; } = tokenization_wav2vec2.VOCAB_FILES_NAMES;
        public string[] model_input_names { get; set; } = ["input_ids", "attention_mask"];
        public bool do_lower_case { get; set; }       
        public string target_lang { get; set; }
        public Dictionary<string, dynamic> vocab { get; set; }
        public Dictionary<string, dynamic> encoder { get; set; }
        public Dictionary<long, dynamic> decoder { get; set; }

        public Wav2Vec2CTCTokenizer(Dictionary<string, dynamic> kwargs) : base(kwargs)
        {
        }

        public Wav2Vec2CTCTokenizer(string vocab_file, string bos_token = "<s>", string eos_token = "</s>", string unk_token = "<unk>", string pad_token = "<pad>",
                                    string word_delimiter_token = "|", string replace_word_delimiter_char = " ", bool do_lower_case = false, string target_lang = null,
                                    Dictionary<string, dynamic> kwargs = null) :
            base(kwargs)
        {
            this._word_delimiter_token = word_delimiter_token;

            this.do_lower_case = do_lower_case;
            this.replace_word_delimiter_char = replace_word_delimiter_char;
            this.target_lang = target_lang;

            this.vocab = FileHelper.ReadFileAsJson(vocab_file);

            // if target lang is defined vocab must be a nested dict
            // with each target lang being one vocabulary
            if (target_lang is not null)
            {
                this.encoder = this.vocab[target_lang];
            }
            else
            {
                this.encoder = this.vocab;
            }

            this.decoder = new Dictionary<long, dynamic>();

            base.kwargs = (new Dictionary<string, dynamic>()
            {
                {"unk_token" , unk_token },
                {"bos_token" , bos_token },
                {"eos_token" , eos_token },
                {"pad_token" , pad_token },
                {"do_lower_case" , do_lower_case },
                {"word_delimiter_token" , word_delimiter_token },
                {"replace_word_delimiter_char" , replace_word_delimiter_char },
                {"target_lang" , target_lang },
                {"special_tokens_pattern"  , "none" }
            }).update(kwargs);

            base.Init();

            foreach (var item in this.encoder)
            {
                this.decoder.Add(item.Value, item.Key);
            }

            // make sure that tokens made of several
            // characters are not split at tokenization
            foreach (string token in this.encoder.Keys)
            {
                if (token.Length > 1)
                {
                    this.add_tokens(new AddedToken(token, rstrip: true, lstrip: true, normalized: false));
                }
            }
        }

        private int _add_tokens(List<dynamic> new_tokens, bool special_tokens = false)
        {
            // Overwritten to never strip!
            var to_add = new List<dynamic>();

            foreach (var token in new_tokens)
            {
                if (token is string)
                {
                    to_add.Add(new AddedToken(token, rstrip: false, lstrip: false, normalized: false));
                }
                else
                {
                    to_add.Add(token);
                }
            }

            return base._add_tokens(to_add, special_tokens);
        }

        public override Dictionary<string, int> getVocab()
        {
            var vocab = this.encoder.ToDictionary();

            vocab.update(this.added_tokens_encoder);

            return vocab.ToDictionary(item => item.Key, item => (int)item.Value);
        }

        public override dynamic batch_decode(List<dynamic> sequences, bool skip_special_tokens = false, bool? clean_up_tokenization_spaces = null, bool output_char_offsets = false, Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            bool output_word_offsets = kwargs.get("output_word_offsets", false);

            kwargs["clean_up_tokenization_spaces"] = clean_up_tokenization_spaces;
            kwargs["output_char_offsets"] = output_char_offsets;
            kwargs["output_word_offsets"] = output_word_offsets;

            var batch_decoded = sequences.Select(seq => this.decode(this.get_flatten_sequence(seq), skip_special_tokens: skip_special_tokens, kwargs: kwargs)).ToList();

            if (output_char_offsets || output_word_offsets)
            {
                return batch_decoded[0][0] as Wav2Vec2CTCTokenizerOutput;
            }

            return batch_decoded;
        }

        /// <summary>
        /// Overridden to prioritize vocabulary tokens over added tokens for nested vocabularies.
        /// </summary>
        /// <param name="ids"></param>
        /// <param name="skip_special_tokens"></param>
        /// <returns></returns>
        public override List<string> convert_ids_to_tokens(List<int> ids, bool skip_special_tokens = false)
        {
            if (ids.Count == 1)
            {
                var id = ids[0];

                if (this.decoder.ContainsKey(id))
                {
                    return this.decoder[id];
                }

                return new List<string>() { this._added_tokens_decoder.ContainsKey(id) ? this._added_tokens_decoder[id].content : this.unk_token };
            }

            var tokens = new List<string>();

            var all_special_ids = this.all_special_ids.ToHashSet();

            foreach (var index in ids)
            {
                if (skip_special_tokens && all_special_ids.Contains(index))
                {
                    continue;
                }

                if (this.decoder.ContainsKey(index))
                {
                    tokens.Add(this.decoder[index]);
                }
                else if (this._added_tokens_decoder.ContainsKey(index))
                {
                    tokens.Add(this._added_tokens_decoder[index].content);
                }
                else
                {
                    tokens.Add(this.unk_token);
                }
            }

            return tokens;
        }

        protected override dynamic _decode(List<int> token_ids, bool skip_special_tokens = false, bool? clean_up_tokenization_spaces = null, Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            bool group_tokens = kwargs.get<bool>("group_tokens", true);
            bool spaces_between_special_tokens = kwargs.get<bool>("spaces_between_special_tokens", false);
            bool? output_word_offsets = kwargs.get<bool?>("output_word_offsets", false);
            bool? output_char_offsets = kwargs.get<bool?>("output_char_offsets", false);

            // Don't skip special tokens in convert_ids_to_tokens so we can handle word_delimiter_token specially;
            var filtered_tokens = this.convert_ids_to_tokens(token_ids, skip_special_tokens: false);

            var result = new List<string>();

            var all_special_tokens = this.all_special_tokens.ToHashSet();

            foreach (var token in filtered_tokens)
            {
                if (skip_special_tokens && all_special_tokens.Contains(token) && token != this.word_delimiter_token)
                {
                    continue;
                }

                result.Add(token);
            }

            var string_output = this.convert_tokens_to_string(
                result,
                group_tokens: group_tokens,
                spaces_between_special_tokens: spaces_between_special_tokens,
                output_word_offsets: output_word_offsets.Value,
                output_char_offsets: output_char_offsets.Value);

            var text = string_output["text"];

            clean_up_tokenization_spaces = clean_up_tokenization_spaces is not null ? clean_up_tokenization_spaces : this.clean_up_tokenization_spaces;

            if (clean_up_tokenization_spaces == true)
            {
                text = this.clean_up_tokenization(text);
            }

            if (output_word_offsets == true || output_char_offsets == true)
            {
                return new Wav2Vec2CTCTokenizerOutput() { text = text, char_offsets = string_output["char_offsets"], word_offsets = string_output["word_offsets"] };
            }

            return text;
        }

        /// <summary>
        /// Converts a connectionist-temporal-classification (CTC) output tokens into a single string.
        /// </summary>
        /// <param name="tokens"></param>
        /// <param name="group_tokens"></param>
        /// <param name="spaces_between_special_tokens"></param>
        /// <param name="output_char_offsets"></param>
        /// <param name="output_word_offsets"></param>
        /// <returns></returns>
        private Dictionary<string, dynamic> convert_tokens_to_string(List<string> tokens, bool group_tokens = true,
                 bool spaces_between_special_tokens = false, bool output_char_offsets = false, bool output_word_offsets = false)
        {
            if (tokens.Count == 0)
            {
                return new Dictionary<string, dynamic>() { { "text", "" }, { "char_offsets", null }, { "word_offsets", null } };
            }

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

            // replace delimiter token
            processed_chars = processed_chars.Select(item => item == word_delimiter_token ? replace_word_delimiter_char : item);

            // retrieve offsets
            List<Dictionary<string, dynamic>> char_offsets = null;
            List<Dictionary<string, dynamic>> word_offsets = null;

            if (output_char_offsets || output_word_offsets)
            {
                char_offsets = this._compute_offsets(char_repetitions, chars, this.pad_token);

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

                // retrieve word offsets from character offsets
                word_offsets = null;

                if (output_word_offsets)
                {
                    word_offsets = this._get_word_offsets(char_offsets, this.replace_word_delimiter_char);
                }

                // don't output chars if not set to True
                if (!output_char_offsets)
                {
                    char_offsets = null;
                }
            }

            // join to string
            var join_char = spaces_between_special_tokens ? " " : "";

            var @string = string.Join(join_char, processed_chars).Trim();

            if (this.do_lower_case)
            {
                @string = @string.ToLower();
            }

            return new Dictionary<string, dynamic>() { { "text", @string }, { "char_offsets", char_offsets }, { "word_offsets", word_offsets } };
        }

        internal override List<Dictionary<string, dynamic>> _get_word_offsets(List<Dictionary<string, dynamic>> offsets, string word_delimiter_char = " ")
        {
            var word_offsets = new List<Dictionary<string, dynamic>>();

            var last_state = "SPACE";
            var word = "";
            var start_offset = 0l;
            var end_offset = 0l;
            var i = 0;

            foreach (var offset in offsets)
            {
                var @char = offset["char"];
                var state = @char == word_delimiter_char ? "SPACE" : "WORD";

                if (state == last_state)
                {
                    // If we are in the same state as before, we simply repeat what we've done before
                    end_offset = offset["end_offset"];
                    word += @char;
                }
                else
                {
                    // Switching state
                    if (state == "SPACE")
                    {
                        // Finishing a word
                        word_offsets.Add(new Dictionary<string, dynamic>() { { "word", word }, { "start_offset", start_offset }, { "end_offset", end_offset } });
                    }
                    else
                    {
                        // Starting a new word
                        start_offset = offset["start_offset"];
                        end_offset = offset["end_offset"];
                        word = @char;
                    }
                }

                last_state = state;


                i++;
            }

            if (last_state == "WORD")
            {
                word_offsets.Add(new Dictionary<string, dynamic>() { { "word", word }, { "start_offset", start_offset }, { "end_offset", end_offset } });
            }

            return word_offsets;
        }

        private List<Dictionary<string, dynamic>> _compute_offsets(List<int> char_repetitions, List<string> chars, string ctc_token)
        {
            var end_indices = np.asarray(char_repetitions.ToArray()).cumsum();
            var start_indices = np.concatenate((np.array([0]), end_indices[":-1"]));

            var zip = chars.Zip(TorchHelper.GetInt64Array(start_indices.tolist()), (t, s) => new { t, s }).Zip(TorchHelper.GetInt64Array(end_indices.tolist()), (pair, e) => (pair.t, pair.s, e));

            var offsets = new List<Dictionary<string, dynamic>>();

            foreach (var (t, s, e) in zip)
            {
                if (t != ctc_token.ToString())
                {
                    offsets.Add(new Dictionary<string, dynamic>() { { "char", t }, { "start_offset", s }, { "end_offset", e } });
                }
            }

            return offsets;
        }

        /// <summary>
        /// Converts a string into a sequence of tokens (string), using the tokenizer.
        /// </summary>
        /// <param name="text"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        protected override List<string> _tokenize(string text, Dictionary<string, dynamic> kwargs = null)
        {
            if (this.do_lower_case)
            {
                text = text.ToUpper();
            }

            return text.Replace(" ", this.word_delimiter_token).Select(item => item.ToString()).ToList();
        }
    }
}
