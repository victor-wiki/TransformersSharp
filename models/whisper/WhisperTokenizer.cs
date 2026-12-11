using NumSharp;
using SharpUtility.Extension;
using SharpUtility.Helper;
using System.Text.RegularExpressions;
using TokenizersSharp.core;
using TokenizersSharp.core.postProcessor;
using TokenizersSharp.Model;
using TorchSharp;
using TorchSharpUtility.Helper;
using TransformersSharp.Extension;
using TransformersSharp.Helper;
using TransformersSharp.tokenization_utils;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.models.whisper
{
    /// <summary>
    /// Construct a "fast" Whisper tokenizer (backed by HuggingFace's *tokenizers* library).
    /// 
    /// This tokenizer inherits from [`PreTrainedTokenizerFast`] which contains most of the main methods. Users should
    /// refer to this superclass for more information regarding those methods.
    /// </summary>
    public class WhisperTokenizer : TokenizersBackend
    {
        private Dictionary<string, int> _vocab = null;
        private List<dynamic> _merges = null;

        public override Dictionary<string, string> vocab_files_names { get; } = new Dictionary<string, string>()
        {
            {"vocab_file", "vocab.json" },
            {"tokenizer_file", "tokenizer.json" },
            {"merges_file", "merges.txt" },
            {"normalizer_file", "normalizer.json" }
        };

        public static readonly string[] model_input_names = ["input_ids", "attention_mask"];
        public Dictionary<string, dynamic> english_spelling_normalizer { get; set; }
        public string timestamp_pat { get; set; }
        public string language { get; set; }
        public string task { get; set; }
        public bool predict_timestamps { get; set; }

        public override List<int> prefix_tokens
        {
            get
            {
                this.bos_token_id = this.convert_tokens_to_ids(["<|startoftranscript|>"]).FirstOrDefault();
                var translate_token_id = this.convert_tokens_to_ids(["<|translate|>"])?.FirstOrDefault();
                var transcribe_token_id = this.convert_tokens_to_ids(["<|transcribe|>"]).FirstOrDefault();
                var notimestamps_token_id = this.convert_tokens_to_ids(["<|notimestamps|>"])?.FirstOrDefault();

                var langs = tokenization_whisper.LANGUAGES.Keys.ToList();

                string language_id = null;

                if (this.language is not null)
                {
                    this.language = this.language.ToLower();

                    if (tokenization_whisper.TO_LANGUAGE_CODE.ContainsKey(this.language))
                    {
                        language_id = tokenization_whisper.TO_LANGUAGE_CODE[this.language];
                    }
                    else if (tokenization_whisper.TO_LANGUAGE_CODE.Values.Contains(this.language))
                    {
                        language_id = this.language;
                    }
                    else
                    {
                        var is_language_code = this.language.Length == 2;

                        throw new ValueError($"Unsupported language: {this.language}. Language should be one of:" +
                            $" {(is_language_code ? tokenization_whisper.TO_LANGUAGE_CODE.Values.ToFridenlyString() : tokenization_whisper.TO_LANGUAGE_CODE.Keys.ToFridenlyString())}");
                    }
                }

                if (this.task is not null)
                {
                    if (!tokenization_whisper.TASK_IDS.Contains(this.task))
                    {
                        throw new ValueError($"Unsupported task: {this.task}. Task should be in: {tokenization_whisper.TASK_IDS.ToFridenlyString()}");
                    }
                }

                List<int> bos_sequence = bos_token_id is null? []: [bos_token_id.Value];

                if (this.language is not null)
                {
                    bos_sequence.Add(bos_token_id.Value + 1 + langs.IndexOf(language_id));
                }

                if (this.task is not null)
                {
                    bos_sequence.Add(this.task == "transcribe" ? transcribe_token_id : translate_token_id.Value);
                }

                if (!predict_timestamps)
                {
                    bos_sequence.Add(notimestamps_token_id.Value);
                }

                return bos_sequence;
            }
        }

        public WhisperTokenizer()
        {

        }

        public WhisperTokenizer(Dictionary<string, dynamic> kwargs) : base(kwargs: kwargs)
        {
        }

        public WhisperTokenizer(dynamic vocab = null, dynamic merges = null, string normalizer_file = null,
            dynamic unk_token = null, dynamic bos_token = null, dynamic eos_token = null,
            bool add_prefix_space = false, string language = null, string task = null, bool predict_timestamps = false,
            Dictionary<string, dynamic> kwargs = null) : base(kwargs: kwargs)
        {
            unk_token ??= "<|endoftext|>";
            bos_token ??= "<|endoftext|>";
            eos_token ??= "<|endoftext|>";

            this._vocab = vocab is not null ? vocab : new Dictionary<string, int>();
            this._merges = merges is not null ? merges : new List<dynamic>();

            TokenizerModelInfo modelInfo = new TokenizerModelInfo()
            {
                type = "BPE",
                vocab = this._vocab,
                merges = this._merges,
                dropout = null,
                continuing_subword_prefix = "",
                end_of_word_suffix = "",
                fuse_unk = false
            };

            TokenizerInfo tokenizerInfo = new TokenizerInfo()
            {
                model = modelInfo,
            };

            TokenizerConfigInfo configInfo = new TokenizerConfigInfo()
            {
                bos_token = bos_token?.ToString(),
                eos_token = eos_token?.ToString(),
                unk_token = unk_token?.ToString()
            };

            this._tokenizer = new Tokenizer(tokenizerInfo, configInfo);

            this._tokenizer.pre_tokenizer = new TokenizersSharp.core.preTokenizer.ByteLevel(new PreTokenizerInfo() { add_prefix_space = add_prefix_space });
            this._tokenizer.decoder = new TokenizersSharp.core.decoder.ByteLevel(new DecoderInfo());

            base.kwargs = (new Dictionary<string, dynamic>()
            {
                {"unk_token" , unk_token },
                {"bos_token" , bos_token },
                {"eos_token" , eos_token },
                {"add_prefix_space" , add_prefix_space },
                {"normalizer_file", normalizer_file },
                {"language", language },
                {"task", task },
                {"predict_timestamps", predict_timestamps }
            }).update(kwargs);

            base.Init();

            if (normalizer_file is not null)
            {
                this.english_spelling_normalizer = FileHelper.ReadFileAsJson(normalizer_file);
            }
            else
            {
                this.english_spelling_normalizer = null;
            }

            this.timestamp_pat = @"<\|(\d+\.\d+)\|>";
            this.language = language;
            this.task = task;
            this.predict_timestamps = predict_timestamps;
            this.set_prefix_tokens();
        }

        /// <summary>
        /// Override the prefix tokens appended to the start of the label sequence. This method can be used standalone to
        /// update the prefix tokens as required when fine-tuning
        /// </summary>
        /// <param name="language"></param>
        /// <param name="task"></param>
        /// <param name="predict_timestamps"></param>
        public void set_prefix_tokens(string languag = null, string task = null, bool? predict_timestamps = null)
        {
            this.language = language is not null ? language : this.language;
            this.task = task is not null ? task : this.task;
            this.predict_timestamps = predict_timestamps is not null ? predict_timestamps.Value : this.predict_timestamps;

            var prefix_token_ids = this.prefix_tokens;
            var prefixes = this.convert_ids_to_tokens(prefix_token_ids);
            var eos = this.eos_token;
            var eos_token_id = this.eos_token_id;

            var prefix_template = string.Join(" ", prefixes.Select(token => $"{token}:0"));

            this._tokenizer.post_processor = new TemplateProcessing(new PostProcessorInfo()
            {
                single = TemplateProcessing.parseSingleOrPair($"{prefix_template} $A:0 {eos}:0"),
                pair = TemplateProcessing.parseSingleOrPair($"{prefix_template} $A:0 $B:1 {eos}:1"),
                special_tokens = new Dictionary<string, PostProcessorSpecialTokenInfo>()
                {
                    { eos, new PostProcessorSpecialTokenInfo(){ id = eos_token_id.ToString(), ids = prefix_token_ids, tokens = prefixes  } }
                }
            });
        }

        internal (string, Dictionary<string, dynamic>) _decode_asr(dynamic model_outputs, dynamic return_timestamps = null, bool? return_language = null, float? time_precision = null)
        {
            return tokenization_whisper._decode_asr(
                this,
                model_outputs,
                return_timestamps: return_timestamps,
                return_language: return_language,
                time_precision: time_precision
            );
        }

        internal List<int> _strip_prompt(dynamic token_ids, int prompt_token_id, int decoder_start_token_id)
        {
            if (!ObjectHelper.IsList(token_ids))
            {
                token_ids = this._convert_to_list(token_ids);
            }

            // handle case of empty token_ids for decoding with timestamps.
            // at this point token_ids is a list, so it is safe to use if not check.
            if (!token_ids.HasValue())
            {
                return token_ids;
            }

            var has_prompt = token_ids[0] == prompt_token_id;

            if (has_prompt)
            {
                if (token_ids.Contains(decoder_start_token_id))
                {
                    return token_ids.Skip(token_ids.IndexOf(decoder_start_token_id)).ToList();
                }
                else
                {
                    return [];
                }
            }

            return token_ids;

        }

        /// <summary>
        /// Copied from transformers.models.whisper.tokenization_whisper.WhisperTokenizer._convert_to_list
        /// </summary>
        /// <param name="token_ids"></param>
        /// <returns></returns>
        private List<int> _convert_to_list(dynamic token_ids)
        {
            // convert type to ndarray if necessary
            if (token_ids is NDArray nda)
            {
                return TorchHelper.GetInt32Array(nda.tolist()).ToList();
            }

            return token_ids;
        }

        public override List<dynamic> decode(dynamic token_ids, bool skip_special_tokens = false, bool output_char_offsets = false, Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            bool? clean_up_tokenization_spaces = kwargs.get<bool?>("clean_up_tokenization_spaces", null);
            bool output_offsets = kwargs.get<bool>("output_offsets", false);
            float time_precision = kwargs.get<float>("time_precision", 0.02f);
            bool decode_with_timestamps = kwargs.get<bool>("decode_with_timestamps", false);
            bool normalize = kwargs.get<bool>("normalize", false);
            bool basic_normalize = kwargs.get<bool>("basic_normalize", false);
            bool remove_diacritics = kwargs.get<bool>("remove_diacritics", false);

            dynamic filtered_ids = this._preprocess_token_ids(token_ids, skip_special_tokens = skip_special_tokens);

            var text = base.decode(
                   token_ids: filtered_ids as object,
                   skip_special_tokens: skip_special_tokens,
                   kwargs: kwargs
               );

            if (decode_with_timestamps)
            {
                // legacy method to decode timestamps when not included in the tokenizer vocabulary
                if (ObjectHelper.IsList(filtered_ids) && filtered_ids.HasValue() && ObjectHelper.IsList(filtered_ids[0]))
                {
                    // batched input: process each sequence individually
                    text = (filtered_ids as List<dynamic>).Select(seq => this._decode_with_timestamps(token_ids: seq, time_precision: time_precision, skip_special_tokens: skip_special_tokens)).ToList();
                }
                else
                {
                    text = this._decode_with_timestamps(filtered_ids, time_precision: time_precision, skip_special_tokens: skip_special_tokens);
                }
            }
            else
            {
                // Handle both single string and batch (list of strings) outputs
                if (ObjectHelper.IsList(text))
                {
                    text = text.Select(t => this._filter_timestamp_ids(t)).ToList();
                }
                else
                {
                    text = this._filter_timestamp_ids(text);
                }
            }

            // retrieve offsets
            if (output_offsets)
            {
                var offsets = this._compute_offsets(token_ids, time_precision: time_precision);

                return new List<dynamic>() { new Dictionary<string, dynamic>() { { "text", text }, { "offsets", offsets } } };
            }

            return text;
        }

        /// <summary>
        /// Compute offsets for a given tokenized input
        /// </summary>
        /// <param name="token_ids"></param>
        /// <param name="time_precision"></param>
        /// <param name="segment_size"></param>
        /// <returns></returns>
        private List<Dictionary<string,dynamic>> _compute_offsets(dynamic token_ids, float time_precision = 0.02f, int segment_size = 1500)
        {
            var offsets = new List<Dictionary<string,dynamic>>();

            // ensure torch tensor of token ids is placed on cpu
            if (token_ids is torch.Tensor || token_ids is List<torch.Tensor>)
            {
                token_ids = TorchHelper.TensorToNDArray(token_ids.cpu().tolist());
            }
            else
            {
                token_ids = np.array(token_ids is List<NDArray> ? token_ids.ToArrary() : token_ids);
            }

            if (token_ids.shape[0] > 1 && token_ids.shape.Length > 1)
            {
                throw new ValueError("Can only process a single input at a time");
            }

            var timestamp_begin = this.all_special_ids[-1] + 1;
            var timestamp_tokens = token_ids >= timestamp_begin;

            NDArray consecutive = np.where(timestamp_tokens[":-1"] & timestamp_tokens["1:"])[0] + 1;

            if(consecutive.shape[0] == 0 && timestamp_tokens.sum() <= 1)
            {
                // either there are no timestamps or there are no consecutive ones
                return new List<Dictionary<string,dynamic>>();
            }
            else if(consecutive.Contains(np.where(timestamp_tokens)[0][-1] + 1))
            {
                // we add the final timestamp if it is not already in the list
                consecutive = np.append(consecutive, np.where(timestamp_tokens)[0][-1] + 1);
            }

            var last_slice = np.where(timestamp_tokens)[0][0];
            var cur_max_timestamp = 0;
            var prev_segments_len = 0;

            foreach(NDArray current_slice in consecutive)
            {
                var sliced_tokens = token_ids[last_slice : current_slice];

                if(LengthHelper.GetLength(sliced_tokens)>1)
                {
                    var start_timestamp_position = sliced_tokens[0].item() - timestamp_begin;
                    var end_timestamp_position = sliced_tokens[-1].item() - timestamp_begin;

                    if(start_timestamp_position < cur_max_timestamp)
                    {
                        // next segment has started
                        var is_single_ending = last_slice >= 2 && !(token_ids[last_slice - 2] >= timestamp_begin && token_ids[last_slice - 1] >= timestamp_begin);

                        if(is_single_ending)
                        {
                            prev_segments_len += segment_size;
                        }
                        else
                        {
                            prev_segments_len += cur_max_timestamp;
                        }
                    }

                    cur_max_timestamp = end_timestamp_position;

                    // strip timestamp tokens from the text output
                    sliced_tokens = this._preprocess_token_ids(sliced_tokens);
                    var text = this._decode(sliced_tokens);
                    text = this._filter_timestamp_ids(text);

                    offsets.Add(new Dictionary<string, dynamic>()
                    {
                        { "text", text },
                        { "timestamp", (
                            start_timestamp_position * time_precision + prev_segments_len * time_precision,
                            end_timestamp_position * time_precision + prev_segments_len * time_precision
                        ) }
                    });
                }

                last_slice = current_slice;
            }

            return offsets;
        }

        private dynamic _filter_timestamp_ids(dynamic text)
        {
            return Regex.Replace(text, this.timestamp_pat, "");
        }

        /// <summary>
        /// Timestamp tokens are above the special tokens' id range and are ignored by `decode()`. This method decodes
        /// given tokens with timestamps tokens annotated, e.g. "<|1.08|>".
        /// </summary>
        /// <param name="token_ids"></param>
        /// <param name="skip_special_tokens"></param>
        /// <param name="time_precision"></param>
        /// <param name="segment_size"></param>
        /// <returns></returns>
        private dynamic _decode_with_timestamps(dynamic token_ids, bool skip_special_tokens = false, float time_precision = 0.02f, int segment_size = 1500)
        {
            var timestamp_begin = this.all_special_ids.LastOrDefault() + 1;
            var outputs = new List<dynamic>();

            var cur_max_timestamp = 0.0f;
            var prev_segments_len = 0.0f;
            var penultimate_timestamp = 0.0f;

            int i = 0;

            foreach (var token in token_ids)
            {
                if (token >= timestamp_begin)
                {
                    var timestamp = (float)((token - timestamp_begin) * time_precision);

                    if (timestamp < cur_max_timestamp)
                    {
                        // next segment has started
                        var last_was_single_ending = i >= 2 && !(token_ids[i - 1] >= timestamp_begin && token_ids[i - 2] >= timestamp_begin);

                        if (last_was_single_ending)
                        {
                            prev_segments_len += time_precision * segment_size;
                        }
                        else
                        {
                            cur_max_timestamp = penultimate_timestamp;
                            prev_segments_len += penultimate_timestamp;
                            outputs = outputs.SkipLast(2).ToList();
                        }
                    }

                    penultimate_timestamp = cur_max_timestamp;
                    cur_max_timestamp = timestamp;

                    outputs.Add($"<|{(timestamp + prev_segments_len).ToFixed(2)}|>");
                    outputs.Add(new List<string>());
                }
                else
                {
                    outputs[outputs.Count - 1].Add(token);
                }

                i++;
            }

            // Decode token sequences outside list comprehension to avoid super() resolution issues
            var decoded_outputs = new List<dynamic>();

            foreach (var s in outputs)
            {
                if (s is string)
                {
                    decoded_outputs.Add(s);
                }
                else if (s is List<string> && s.Count > 0)
                {
                    decoded_outputs.Add(base.decode(s as object, skip_special_tokens: skip_special_tokens));
                }
                else
                {
                    decoded_outputs.Add("");
                }
            }

            return string.Join("", decoded_outputs);
        }

        /// <summary>
        /// Pre-process the token ids for decoding by removing the prompt tokens ids and timestamp token ids.
        /// </summary>
        /// <param name="token_ids"></param>
        /// <param name="skip_special_tokens"></param>
        /// <returns></returns>
        private dynamic _preprocess_token_ids(dynamic token_ids, bool skip_special_tokens = false)
        {
            if (skip_special_tokens)
            {
                var prompt_token_id = this.convert_tokens_to_ids(["<|startofprev|>"]).FirstOrDefault();
                var decoder_start_token_id = this.convert_tokens_to_ids(["<|startoftranscript|>"]).FirstOrDefault();

                token_ids = this._strip_prompt(token_ids, prompt_token_id, decoder_start_token_id);
            }

            return token_ids;
        }
    }
}
