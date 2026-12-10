using NumSharp;
using SharpUtility.Extension;
using SharpUtility.Helper;
using TorchSharpUtility.Helper;
using TransformersSharp.utils;

namespace TransformersSharp.models.whisper
{
    public class tokenization_whisper
    {
        private static Dictionary<string, string> _TO_LANGUAGE_CODE = null;

        public static readonly List<string> TASK_IDS = ["translate", "transcribe"];

        public static readonly Dictionary<string, string> LANGUAGES = new Dictionary<string, string>()
        {
            {"en", "english"},
            {"zh", "chinese"},
            {"de", "german"},
            {"es", "spanish"},
            {"ru", "russian"},
            {"ko", "korean"},
            {"fr", "french"},
            {"ja", "japanese"},
            {"pt", "portuguese"},
            {"tr", "turkish"},
            {"pl", "polish"},
            {"ca", "catalan"},
            {"nl", "dutch"},
            {"ar", "arabic"},
            {"sv", "swedish"},
            {"it", "italian"},
            {"id", "indonesian"},
            {"hi", "hindi"},
            {"fi", "finnish"},
            {"vi", "vietnamese"},
            {"he", "hebrew"},
            {"uk", "ukrainian"},
            {"el", "greek"},
            {"ms", "malay"},
            {"cs", "czech"},
            {"ro", "romanian"},
            {"da", "danish"},
            {"hu", "hungarian"},
            {"ta", "tamil"},
            {"no", "norwegian"},
            {"th", "thai"},
            {"ur", "urdu"},
            {"hr", "croatian"},
            {"bg", "bulgarian"},
            {"lt", "lithuanian"},
            {"la", "latin"},
            {"mi", "maori"},
            {"ml", "malayalam"},
            {"cy", "welsh"},
            {"sk", "slovak"},
            {"te", "telugu"},
            {"fa", "persian"},
            {"lv", "latvian"},
            {"bn", "bengali"},
            {"sr", "serbian"},
            {"az", "azerbaijani"},
            {"sl", "slovenian"},
            {"kn", "kannada"},
            {"et", "estonian"},
            {"mk", "macedonian"},
            {"br", "breton"},
            {"eu", "basque"},
            {"is", "icelandic"},
            {"hy", "armenian"},
            {"ne", "nepali"},
            {"mn", "mongolian"},
            {"bs", "bosnian"},
            {"kk", "kazakh"},
            {"sq", "albanian"},
            {"sw", "swahili"},
            {"gl", "galician"},
            {"mr", "marathi"},
            {"pa", "punjabi"},
            {"si", "sinhala"},
            {"km", "khmer"},
            {"sn", "shona"},
            {"yo", "yoruba"},
            {"so", "somali"},
            {"af", "afrikaans"},
            {"oc", "occitan"},
            {"ka", "georgian"},
            {"be", "belarusian"},
            {"tg", "tajik"},
            {"sd", "sindhi"},
            {"gu", "gujarati"},
            {"am", "amharic"},
            {"yi", "yiddish"},
            {"lo", "lao"},
            {"uz", "uzbek"},
            {"fo", "faroese"},
            {"ht", "haitian creole"},
            {"ps", "pashto"},
            {"tk", "turkmen"},
            {"nn", "nynorsk"},
            {"mt", "maltese"},
            {"sa", "sanskrit"},
            {"lb", "luxembourgish"},
            {"my", "myanmar"},
            {"bo", "tibetan"},
            {"tl", "tagalog"},
            {"mg", "malagasy"},
            {"as", "assamese"},
            {"tt", "tatar"},
            {"haw", "hawaiian"},
            {"ln", "lingala"},
            {"ha", "hausa"},
            {"ba", "bashkir"},
            {"jw", "javanese"},
            {"su", "sundanese"},
            {"yue", "cantonese" }
        };

        // language code lookup by name, with a few language aliases
        public static Dictionary<string, string> TO_LANGUAGE_CODE
        {
            get
            {
                if (_TO_LANGUAGE_CODE == null)
                {
                    _TO_LANGUAGE_CODE = new Dictionary<string, string>();
                }
                else
                {
                    return _TO_LANGUAGE_CODE;
                }

                foreach (var (language, code) in LANGUAGES)
                {
                    _TO_LANGUAGE_CODE.Add(language, code);
                }

                _TO_LANGUAGE_CODE.update(new Dictionary<string, string>()
                {
                    {"burmese", "my"},
                    {"valencian", "ca"},
                    {"flemish", "nl"},
                    {"haitian", "ht"},
                    {"letzeburgesch", "lb"},
                    {"pushto", "ps"},
                    {"panjabi", "pa"},
                    {"moldavian", "ro"},
                    {"moldovan", "ro"},
                    {"sinhalese", "si"},
                    {"castilian", "es"},
                    {"mandarin", "zh"}
                });

                return _TO_LANGUAGE_CODE;
            }
        }

        /// <summary>
        /// Internal method meant to only be used by asr pipeline. Handles all the little quirks specific to whisper to handle
        /// the various options not allowed in other seq2seq models
        /// </summary>
        /// <param name="tokenizer"></param>
        /// <param name="return_timestamps"></param>
        /// <param name="return_language"></param>
        /// <param name="time_precision"></param>
        internal static (string, Dictionary<string,dynamic>) _decode_asr(WhisperTokenizer tokenizer, dynamic model_outputs, dynamic return_timestamps = null, bool? return_language = null, float? time_precision = null, int? segment_size = 1500)
        {
            string last_language = null;

            Func<Dictionary<string, dynamic>> new_chunk = () =>
            {
                return new Dictionary<string, dynamic>() { { "language", last_language }, { "timestamp", new List<string>() { null, null } }, { "text", "" } };
            };

            // Welcome to the state machine !
            var chunks = new List<Dictionary<string, dynamic>>();
            var chunk = new_chunk();
            var time_offset = 0.0f;
            var timestamp_begin = tokenizer.convert_tokens_to_ids(["<|notimestamps|>"]).FirstOrDefault() + 1;
            var previous_tokens = new List<List<int>>();
            var previous_token_timestamps = new List<List<(float,float)>>();
            var skip = false;
            dynamic right_stride_start = null;

            var all_special_ids = tokenizer.all_special_ids.ToHashSet();
            var prompt_token_id = tokenizer.convert_tokens_to_ids(["<|startofprev|>"]).FirstOrDefault();
            var decoder_start_token_id = tokenizer.convert_tokens_to_ids(["<|startoftranscript|>"]).FirstOrDefault();

            int chunk_id = 0;
            int chunk_len = 0;
            int stride_left = 0;
            int stride_right = 0;
            float[] token_timestamps = null;

            // - iterate over all outputs
            foreach (var output in model_outputs)
            {
                // We can drop everything to Python list, it's going to make
                // our lives easier
                List<int> token_ids = TorchHelper.GetInt32Array(output["tokens"][0].tolist()).ToList();

                // (possibly) remove the prompt from the token ids
                token_ids = tokenizer._strip_prompt(token_ids, prompt_token_id, decoder_start_token_id);

                if (return_timestamps == "word")
                {
                    token_timestamps = TorchHelper.GetFloatArray(output["token_timestamps"][0].tolist());
                }

                // Those keep track of timestamps within strides
                // Which need to be skipped and resolve all tokens in a single
                // chunk.
                float? last_timestamp = null;
                float first_timestamp = timestamp_begin;

                // long form generation: we need to handle the case where the call to generate returns concatenated segments,
                // with underlying multiple calls to generate
                var cur_max_timestamp = 0.0f;
                var prev_segments_len = 0.0f;
                var penultimate_timestamp = 0.0f;

                if (output.ContainsKey("stride"))
                {
                    var _stride = output["stride"];
                    chunk_len = _stride.Item1;
                    stride_left = _stride.Item2;
                    stride_right = _stride.Item3;

                    // Offset the timings to account for the other `model_outputs`.
                    time_offset -= stride_left;
                    right_stride_start = chunk_len - stride_right;

                    // Keeping track of timestamps within strides
                    // We're going to NOT split on those, and delay until we're
                    // out of BOTH stride. Otherwise lots of issues occur and
                    // corner cases
                    if (stride_left > 0)
                    {
                        first_timestamp = stride_left * 1.0f / time_precision.Value + timestamp_begin;
                    }

                    if (stride_right > 0)
                    {
                        foreach (var token in token_ids.OrderByDescending(item => item))
                        {
                            if (token >= timestamp_begin)
                            {
                                // There can be several token in the right stride
                                // But the last one is ALWAYS going to be skipped
                                if (last_timestamp is not null && ((token - timestamp_begin) * time_precision < right_stride_start))
                                {
                                    break;
                                }

                                last_timestamp = token;
                            }
                        }
                    }
                }

                var current_tokens = new List<int>();
                var current_token_timestamps = new List<(float, float)>();

                // - all tokens within output
                int i = 0;

                foreach (var token in token_ids)
                {
                    // 4 possible states for each token
                    // - 1/ Language code
                    // - 2/ all other special tokens (which we ignore)
                    // - 3/ Timestamp
                    // - 4/ Regular text
                    if (all_special_ids.Contains(token))
                    {
                        // Either language code or other
                        var text = tokenizer.decode(new List<int> { token });

                        // Removing outer shell <|XX|>
                        text = text.Skip(2).SkipLast(2).ToList();
                        var language = LANGUAGES.GetValueOrDefault(text.FirstOrDefault() as string);

                        if (language is not null)
                        {
                            // 1/ Indeed some language
                            // TODO Handle when language is different from the previous
                            // one, and we cannot use timestamped tokens to create chunks
                            if (last_language is not null && language != last_language && !is_return_timestamps(return_timestamps))
                            {
                                previous_tokens.Add(current_tokens);
                                var resolved_tokens = _find_longest_common_sequence(previous_tokens).Item1;
                                var resolved_text = tokenizer.decode(resolved_tokens);
                                chunk["text"] = resolved_text;
                                chunks.Add(chunk);

                                // Flush all our temporary context
                                previous_tokens = [];
                                current_tokens = [];
                                chunk = new_chunk();
                            }

                            chunk["language"] = language;
                            last_language = language;
                        }
                        else
                        {
                            // 2/ This is a regular special token, ignoring it
                        }
                    }
                    else if (token >= timestamp_begin)
                    {
                        // 3/ Timestamp token
                        var timestamp = (float)((token - timestamp_begin) * time_precision);

                        if (timestamp < cur_max_timestamp)
                        {
                            // next segment has started
                            var last_was_single_ending = i >= 2 && !(token_ids[i - 1] >= timestamp_begin && token_ids[i - 2] >= timestamp_begin);

                            if (last_was_single_ending)
                            {
                                prev_segments_len += time_precision.Value * segment_size.Value;
                            }
                            else
                            {
                                cur_max_timestamp = penultimate_timestamp;
                                prev_segments_len += penultimate_timestamp;
                            }
                        }

                        penultimate_timestamp = cur_max_timestamp;
                        cur_max_timestamp = timestamp;

                        var time = (token - timestamp_begin) * time_precision + time_offset + prev_segments_len;

                        time = (float)Math.Round(time.Value, 2);

                        if (last_timestamp > 0 && token >= last_timestamp)
                        {
                            // Whisper outputted a timestamp token, but it falls within
                            // our stride, so we're going to skip it for the time being
                            // and resolve this later
                            // Skip is necessary because timestamp tokens always come
                            // by pair, so we need to skip the next one too (which would mark the start of another chunk).
                            skip = true;
                        }
                        else if (skip || (previous_tokens.HasValue() && token < first_timestamp))
                        {
                            skip = false;
                        }
                        else if (chunk["timestamp"][0] is null)
                        {
                            chunk["timestamp"][0] = time;
                        }
                        else
                        {
                            // This is the end of the timestamp chunk
                            if (time == chunk["timestamp"][0])
                            {
                                // This is a bug in timestamp token output
                                // where we're taking the duplicate token
                                // as a stop where it should be a start.
                                // This is an issue in the underlying model output
                                // Let's just skip it so it becomes de-factor
                                // a start again
                            }
                            else
                            {
                                chunk["timestamp"][1] = time;

                                // Handling merges.
                                previous_tokens.Add(current_tokens);

                                if (return_timestamps == "word")
                                {
                                    previous_token_timestamps.Add(current_token_timestamps);
                                }

                                var (resolved_tokens, resolved_token_timestamps) = _find_longest_common_sequence(previous_tokens, previous_token_timestamps);
                                var resolved_text = tokenizer.decode(resolved_tokens);

                                chunk["text"] = resolved_text;

                                if (return_timestamps == "word")
                                {
                                    chunk["words"] = _collate_word_timestamps(tokenizer, resolved_tokens, resolved_token_timestamps, last_language, return_language??false);
                                }

                                chunks.Add(chunk);

                                // Flush all our temporary context
                                previous_tokens = [];
                                current_tokens = [];
                                previous_token_timestamps = [];
                                current_token_timestamps = [];
                                chunk = new_chunk();
                            }
                        }
                    }
                    else
                    {
                        // 4/ Regular token
                        // We just append to the list of all tokens so we can handle
                        // merges later and decode into text.
                        current_tokens.Add(token);

                        float start_time = 0;
                        float end_time = 0;

                        if (return_timestamps == "word")
                        {
                            if (i == 0)
                            {
                                start_time = (float)Math.Round(0.0 + time_offset, 2);
                            }
                            else
                            {
                                start_time = (float)Math.Round(token_timestamps[i - 1] + time_offset, 2);
                            }

                            end_time = (float)Math.Round(token_timestamps[i] + time_offset, 2);
                            current_token_timestamps.Add((start_time, end_time));
                        }
                    }

                    i++;
                }

                if (output.ContainsKey("stride"))
                {
                    time_offset += chunk_len - stride_right;
                }

                // Leftover tokens
                if (current_tokens.HasValue())
                {
                    previous_tokens.Add(current_tokens);

                    if (return_timestamps == "word")
                    {
                        previous_token_timestamps.Add(current_token_timestamps);
                    }
                }
                else if (!previous_tokens.Any(p => p.HasValue()))
                {
                    chunk = new_chunk();
                    previous_tokens = [];
                    current_tokens = [];
                    previous_token_timestamps = [];
                    current_token_timestamps = [];
                }

                chunk_id++;
            }

            if (previous_tokens.HasValue())
            {
                if (is_return_timestamps(return_timestamps))
                {
                    LogHelper.LogWarnning("Whisper did not predict an ending timestamp, which can happen if audio is cut off in the middle of a word. " +
                        "Also make sure WhisperTimeStampLogitsProcessor was used during generation.");
                }

                // Happens when we don't use timestamps
                var (resolved_tokens, resolved_token_timestamps) = _find_longest_common_sequence(previous_tokens, previous_token_timestamps);
                var resolved_text = tokenizer.decode(resolved_tokens).FirstOrDefault() as string;

                chunk["text"] = resolved_text;

                if (return_timestamps == "word")
                {
                    chunk["words"] = _collate_word_timestamps(tokenizer, resolved_tokens, resolved_token_timestamps, last_language, return_language??false);
                }

                chunks.Add(chunk);
            }

            // Preparing and cleaning up the pipeline output
            var full_text = string.Join("", chunks.Select(chunk => chunk["text"]));

            Dictionary<string, dynamic> optional = null;

            if (is_return_timestamps(return_timestamps) || return_language)
            {
                for (var i = 0; i < chunks.Count; i++)
                {
                    chunk = chunks[i];

                    if (!is_return_timestamps(return_timestamps))
                    {
                        chunk.pop("timestamp");
                    }
                    else
                    {
                        chunk["timestamp"] = chunk["timestamp"].ToList();
                    }

                    if (return_language != true)
                    {
                        chunk.pop("language");
                    }
                }

                if (return_timestamps == "word")
                {
                    var new_chunks = new List<Dictionary<string, dynamic>>();

                    for (var i = 0; i < chunks.Count; i++)
                    {
                        chunk = chunks[i];

                        new_chunks.Add(chunk["words"]);
                    }

                    optional = new Dictionary<string, dynamic>() { { "chunks", new_chunks } };
                }
                else
                {
                    optional = new Dictionary<string, dynamic>() { { "chunks", chunks } };
                }
            }
            else
            {
                optional = new Dictionary<string, dynamic>();
            }

            return (full_text, optional);
        }

        public static bool is_return_timestamps(dynamic return_timestamps)
        {
            return generic.isTrueValue(return_timestamps, true);
        }

        private static List<Dictionary<string, dynamic>> _collate_word_timestamps(WhisperTokenizer tokenizer, List<List<int>> tokens, List<List<(float,float)>> token_timestamps, string language, bool return_language)
        {
            var (words, _, token_indices) = _combine_tokens_into_words(tokenizer, tokens, language);

            var optional_language_field = return_language ? new Dictionary<string, dynamic>() { { "language", language } } : new Dictionary<string, dynamic>();

            var timings = new List<Dictionary<string, dynamic>>();

            for (var i = 0; i < words.Count; i++)
            {
                var word = words[i];
                var indices = token_indices[i];

                var dict = new Dictionary<string, dynamic>()
                {
                    {"text", word },
                    {"timestamp", (token_timestamps[indices[0]][0], token_timestamps[indices[-1]][1]) }
                };

                dict.update(optional_language_field);

                timings.Add(dict);
            }

            return timings;
        }

        /// <summary>
        /// Groups tokens by word. Returns a tuple containing a list of strings with the words, and a list of `token_id`
        /// sequences with the tokens making up each word.
        /// </summary>
        /// <param name="tokenizer"></param>
        /// <param name="tokens"></param>
        /// <param name="language"></param>
        /// <param name="prepend_punctuations"></param>
        /// <param name="append_punctuations"></param>
        /// <returns></returns>
        private static (List<string>, List<List<int>>, List<List<int>>) _combine_tokens_into_words(WhisperTokenizer tokenizer, List<List<int>> tokens, string language = null,
                                                          string prepend_punctuations = "\"'“¡¿([{-", string append_punctuations = "\"'.。,，!！?？:：”)]}、")
        {
            if (language is null)
            {
                language = tokenizer.language;
            }

            if (language is null)
            {
                language = "english";
            }

            List<string> words = null;
            List<List<int>> word_tokens = null;
            List<List<int>> token_indices = null;

            if (ArrayHelper.GetArray("chinese", "japanese", "thai", "lao", "myanmar", "cantonese").Contains(language))
            {
                // These languages don't typically use spaces.
                (words, word_tokens, token_indices) = _split_tokens_on_unicode(tokenizer, tokens);
            }
            else
            {
                (words, word_tokens, token_indices) = _split_tokens_on_spaces(tokenizer, tokens);
            }

            _merge_punctuations(words, word_tokens, token_indices, prepend_punctuations, append_punctuations);

            return (words, word_tokens, token_indices);
        }

        /// <summary>
        /// Merges punctuation tokens with neighboring words.
        /// </summary>
        /// <param name="words"></param>
        /// <param name="tokens"></param>
        /// <param name="indices"></param>
        /// <param name="prepended"></param>
        /// <param name="appended"></param>
        private static void _merge_punctuations(List<string> words, List<List<int>> tokens, List<List<int>> indices, string prepended, string appended)
        {
            // prepend punctuations
            var i = words.Count - 2;
            var j = words.Count - 1;

            while (i >= 0)
            {
                if (words[i].StartsWith(" ") && prepended.Contains(words[i].Trim()))
                {
                    words[j] = words[i] + words[j];
                    tokens[j] = EnumerableHelper.Concat(tokens[i], tokens[j]);
                    indices[j] = EnumerableHelper.Concat(indices[i], indices[j]);
                    words[i] = "";
                    tokens[i] = [];
                    indices[i] = [];
                }
                else
                {
                    j = i;
                }

                i -= 1;
            }

            // append punctuations
            i = 0;
            j = 1;

            while (j < words.Count)
            {
                if (!words[i].EndsWith(" ") && appended.Contains(words[j]))
                {
                    words[i] += words[j];
                    tokens[i] = EnumerableHelper.Concat(tokens[i], tokens[j]);
                    indices[i] = EnumerableHelper.Concat(indices[i], indices[j]);
                    words[j] = "";
                    tokens[j] = [];
                    indices[j] = [];
                }
                else
                {
                    i = j;
                }

                j += 1;
            }

            // remove elements that are now empty
            words = words.Where(word => !string.IsNullOrEmpty(word)).ToList();
            tokens = tokens.Where(token => token.HasValue()).ToList();
            indices = indices.Where(idx => idx.HasValue()).ToList();
        }

        /// <summary>
        /// Combine tokens into words by splitting at any position where the tokens are decoded as valid unicode points.
        /// </summary>
        /// <param name="tokenizer"></param>
        /// <param name="tokens"></param>
        /// <returns></returns>
        private static (List<string>, List<List<int>>, List<List<int>>) _split_tokens_on_unicode(WhisperTokenizer tokenizer, List<List<int>> tokens)
        {
            var decoded_full = tokenizer.decode(tokens, kwargs: new Dictionary<string, dynamic>() { { "decode_with_timestamps", true } });
            string replacement_char = "\ufffd";

            var words = new List<string>();
            var word_tokens = new List<List<int>>();
            var token_indices = new List<List<int>>();
            var current_tokens = new List<List<int>>();
            var current_indices = new List<int>();
            var unicode_offset = 0;

            int token_idx = 0;

            foreach (var token in tokens)
            {
                current_tokens.Add(token);
                current_indices.Add(token_idx);
                var decoded = tokenizer.decode(current_tokens, kwargs: new Dictionary<string, dynamic>() { { "decode_with_timestamps", true } }).FirstOrDefault() as string;

                if (!decoded.Contains(replacement_char)
                   || (unicode_offset + decoded.IndexOf(replacement_char) >= decoded_full.Count)
                   || (decoded_full[unicode_offset + decoded.IndexOf(replacement_char)] == replacement_char)
                   )
                {
                    words.Add(decoded);
                    word_tokens.AddRange(current_tokens);
                    token_indices.Add(current_indices);
                    current_tokens = [];
                    current_indices = [];
                    unicode_offset += decoded.Length;
                }

                token_idx++;
            }

            return (words, word_tokens, token_indices);
        }

        /// <summary>
        /// Combine tokens into words by splitting at whitespace and punctuation tokens.
        /// </summary>
        /// <param name="tokenizer"></param>
        /// <param name="tokens"></param>
        /// <returns></returns>
        private static (List<string>, List<List<int>>, List<List<int>>) _split_tokens_on_spaces(WhisperTokenizer tokenizer, List<List<int>> tokens)
        {
            var (subwords, subword_tokens_list, subword_indices_list) = _split_tokens_on_unicode(tokenizer, tokens);

            var words = new List<string>();
            var word_tokens = new List<List<int>>();
            var token_indices = new List<List<int>>();

            for (var i = 0; i < subwords.Count; i++)
            {
                var subword = subwords[i];
                var subword_tokens = subword_tokens_list[i];
                var subword_indices = subword_indices_list[i];

                var special = subword_tokens[0] >= tokenizer.eos_token_id;
                var with_space = subword.StartsWith(" ");

                var punctuation = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~".Contains(subword.Trim());

                if (special || with_space || punctuation || words.Count == 0)
                {
                    words.Add(subword);
                    word_tokens.Add(subword_tokens);
                    token_indices.Add(subword_indices);
                }
                else
                {
                    words[words.Count - 1] = words.LastOrDefault() + subword;
                    word_tokens.LastOrDefault().AddRange(subword_tokens);
                    token_indices.LastOrDefault().AddRange(subword_indices);
                }
            }

            return (words, word_tokens, token_indices);
        }

        private static (List<List<int>>, List<List<(float,float)>>) _find_longest_common_sequence(List<List<int>> sequences, List<List<(float,float)>> token_timestamp_sequences = null)
        {
            // It would be much harder to do O(n) because of fault tolerance.
            // We actually have a really good property which is that the total sequence
            // MUST be those subsequences in order.
            // If token_timestamp_sequences is provided, will split those sequences in
            // exactly the same way.

            var left_sequence = sequences[0];
            var left_length = left_sequence.Count;
            var total_sequence = new List<List<int>>();
            List<(float,float)> left_token_timestamp_sequence = null;
            List<List<(float,float)>> total_token_timestamp_sequence = null;

            if (token_timestamp_sequences.HasValue())
            {
                left_token_timestamp_sequence = token_timestamp_sequences[0];
                total_token_timestamp_sequence = new List<List<(float, float)>>();
            }

            int seq_idx = 0;

            foreach (List<int> right_sequence in sequences.Skip(1).ToList())
            {
                // index = 0
                var max_ = 0.0f;
                var max_indices = (left_length, left_length, 0, 0);

                var right_length = right_sequence.Count;

                int left_start, left_stop, right_start, right_stop;

                foreach (var i in RangeHelper.GetRange(1, left_length + right_length))
                {
                    // epsilon to favor long perfect matches
                    var eps = i / 10000.0f;

                    // Slightly convoluted because we don't want out of bound indices
                    // This will be necessary for a small conflict resolution optimization
                    // later
                    left_start = Math.Max(0, left_length - i);
                    left_stop = Math.Min(left_length, left_length + right_length - i);
                    var left = np.array(left_sequence[left_start..left_stop]);

                    right_start = Math.Max(0, i - left_length);
                    right_stop = Math.Min(right_length, i);
                    var right = np.array(right_sequence[right_start..right_stop]);

                    // We can only match subsequences of the same size.
                    if (left.__len__() != right.__len__())
                    {
                        throw new RuntimeError("There is a bug within whisper `decode_asr` function, please report it. Dropping to prevent bad inference.");
                    }

                    int matches = 0;

                    if (token_timestamp_sequences.HasValue())
                    {
                        // Get length of longest subsequence of tokens that match
                        // and have timestamps that are in order
                        int idx = 0;

                        foreach (var elem in left)
                        {
                            if ((elem == right[idx]).item<bool>() && (float)TupleHelper.GetTupleItems(left_token_timestamp_sequence)[left_start + idx] <= (float)TupleHelper.GetTupleItems(token_timestamp_sequences[seq_idx + 1])[right_start + idx])
                            {
                                matches++;
                            }

                            idx++;
                        }
                    }
                    else
                    {
                        matches = np.sum(left == right).item<int>();
                    }

                    var matching = matches * 1.0f / i + eps;

                    if (matches > 1 && matching > max_)
                    {
                        max_ = matching;
                        max_indices = (left_start, left_stop, right_start, right_stop);
                    }
                }

                (left_start, left_stop, right_start, right_stop) = max_indices;

                // This is a small conflict optimization since those sequences overlap
                // in audio.
                // We're going to give more confidence to the left sequence
                // for the left of the overlap,
                // and to the right of the sequence, for the right of the overlap
                var left_mid = (int)MathF.Floor((left_stop + left_start) / 2.0f);
                var right_mid = (int)Math.Floor((right_stop + right_start) / 2.0f);
                total_sequence.Add(left_sequence.Take(left_mid).ToList());
                left_sequence = right_sequence.Skip(right_mid).ToList();
                left_length = left_sequence.Count;

                if (token_timestamp_sequences.HasValue())
                {
                    total_token_timestamp_sequence.AddRange(left_token_timestamp_sequence.Take(left_mid).ToList());
                    left_token_timestamp_sequence = token_timestamp_sequences[seq_idx + 1].Skip(right_mid).ToList();
                }

                seq_idx++;
            }

            total_sequence.Add(left_sequence);

            if (token_timestamp_sequences is null)
            {
                return (total_sequence, []);
            }

            if (token_timestamp_sequences.Count > 0)
            {
                total_token_timestamp_sequence.AddRange(left_token_timestamp_sequence);

                return (total_sequence, total_token_timestamp_sequence);
            }
            else
            {
                return (total_sequence, []);
            }
        }
    }
}
