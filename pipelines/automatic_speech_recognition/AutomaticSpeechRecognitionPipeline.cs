using HuggingFaceHubSharp;
using NumSharp;
using SharpUtility.Extension;
using SharpUtility.Helper;
using System.Data;
using System.Reflection;
using TorchSharp;
using TorchSharpUtility.Helper;
using TransformersSharp.Extension;
using TransformersSharp.feature_extraction_utils;
using TransformersSharp.generation.configuration_utils;
using TransformersSharp.modeling_outputs;
using TransformersSharp.modeling_utils;
using TransformersSharp.models.whisper;
using TransformersSharp.pipelines.@base;
using TransformersSharp.tokenization_utils;
using TransformersSharp.typing;
using TransformersSharp.utils;
using static TorchSharp.torch;
using TypeError = PyException.common.TypeError;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.pipelines.automatic_speech_recognition
{
    public class AutomaticSpeechRecognitionPipeline : ChunkPipeline
    {
        protected override bool _pipeline_calls_generate { get; set; } = true;
        protected override bool _load_processor { get; set; } = false;
        protected override bool _load_image_processor { get; set; } = false;
        protected override bool _load_feature_extractor { get; set; } = true;
        protected override bool _load_tokenizer { get; set; } = true;

        // Make sure the docstring is updated when the default generation config is changed
        private GenerationConfig _default_generation_config { get; set; } = new GenerationConfig() { max_new_tokens = 256, num_beams = 5 };

        public string type { get; set; }
        public dynamic decoder { get; set; }

        /// <summary>
        /// Sample stride per output.
        /// </summary>
        private int _align_to
        {
            get
            {
                // XXX: Carefully, this variable will not exist in `seq2seq` setting.
                // Currently chunking is not possible at this level for `seq2seq` so
                // it's ok.
                var align_to = this.model.config.getattr("inputs_to_logits_ratio", 1);

                if (this.model.config.model_type == "lasr_ctc")
                {
                    // TODO: find a standard for that but not easy because input length -> mel length depends on the feature extractor
                    // specific way of doing it
                    // means the model take mel features as input, we align according to the hop length
                    align_to *= this.feature_extractor.hop_length;
                }

                return align_to;
            }
        }

        public AutomaticSpeechRecognitionPipeline(Dictionary<string, dynamic> kwargs = null) : base(kwargs: kwargs) { }

        public AutomaticSpeechRecognitionPipeline(PreTrainedModel model, SequenceFeatureExtractor feature_extractor = null, PreTrainedTokenizerBase tokenizer = null, string task = "", object decoder = null,
               object device = null, Dictionary<string, dynamic> kwargs = null)
               : base(model: model, feature_extractor: feature_extractor, tokenizer: tokenizer, device: device, task: task, kwargs: kwargs)
        {
            // set the model type so we can check we have the right pre- and post-processing parameters
            if (model.config.model_type == "whisper")
            {
                this.type = "seq2seq_whisper";
            }
            else if (models.auto.modeling_auto.Utils.MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING_NAMES.Values.Any(item => item.ToString() == model.GetName()))
            {
                this.type = "seq2seq";
            }
            else if (ArrayHelper.GetArray("parakeet_tdt", "parakeet_rnnt", "nemotron_asr_streaming", "nemotron3_5_asr").Contains(model.config.model_type))
            {
                // All these transducers decode the same way (generate -> sequences); "tdt" is the transducer path.
                this.type = "tdt";
            }
            else if (decoder is not null)
            {
                this.decoder = decoder;
                this.type = "ctc_with_lm";
            }
            else
            {
                this.type = "ctc";
            }
        }

        public override ModelOutput call(object inputs, int? num_workers = null, int? batch_size = null, List<dynamic> args = null, Dictionary<string, dynamic> kwargs = null)
        {
            return base.call(inputs, num_workers, batch_size, args, kwargs);
        }

        protected override (Dictionary<string, dynamic>, Dictionary<string, dynamic>, Dictionary<string, dynamic>) _sanitize_parameters(
             int? chunk_length_s = null, int? stride_length_s = null, bool? ignore_warning = null, Dictionary<string, dynamic> decoder_kwargs = null,
             string return_timestamps = null, bool? return_language = null, Dictionary<string, dynamic> generate_kwargs = null)
        {
            generate_kwargs ??= new Dictionary<string, dynamic>();

            var preprocess_params = new Dictionary<string, dynamic>();
            var forward_params = new Dictionary<string, dynamic>();
            var postprocess_params = new Dictionary<string, dynamic>();

            string type_warning = null;

            // Preprocess params
            if (chunk_length_s is not null)
            {
                if (ArrayHelper.GetArray("seq2seq", "seq2seq_whisper").Contains(this.type) && ignore_warning != true)
                {
                    type_warning = "Using `chunk_length_s` is very experimental with seq2seq models. The results will not necessarily" +
                    " be entirely accurate and will have caveats. More information:" +
                    " https://github.com/huggingface/transformers/pull/20104. Ignore this warning with pipeline(...," +
                    " ignore_warning=True).";

                    if (this.type == "seq2seq_whisper")
                    {
                        type_warning += " To use Whisper for long-form transcription, use rather the model's `generate` method directly " +
                            "as the model relies on it's own chunking mechanism (cf. Whisper original paper, section 3.8. " +
                            "Long-form Transcription).";
                    }

                    LogHelper.LogWarnning(type_warning);
                }

                preprocess_params["chunk_length_s"] = chunk_length_s;
            }

            if (stride_length_s is not null)
            {
                preprocess_params["stride_length_s"] = stride_length_s;
            }

            // Forward params
            // BC: accept a dictionary of generation kwargs (as opposed to **generate_kwargs)
            if (generate_kwargs.ContainsKey("generate_kwargs"))
            {
                forward_params.update(generate_kwargs.pop("generate_kwargs") as Dictionary<string, dynamic>);
            }

            // Default use for kwargs: they are generation-time kwargs
            forward_params.update(generate_kwargs);

            if (this.assistant_model is not null)
            {
                forward_params["assistant_model"] = this.assistant_model;
            }

            if (this.assistant_tokenizer is not null)
            {
                forward_params["tokenizer"] = this.tokenizer;
                forward_params["assistant_tokenizer"] = this.assistant_tokenizer;
            }

            // Postprocess params
            if (decoder_kwargs is not null)
            {
                postprocess_params["decoder_kwargs"] = decoder_kwargs;
            }

            if (return_language is not null)
            {
                if (this.type != "seq2seq_whisper")
                {
                    throw new ValueError("Only Whisper can return language for now.");
                }

                postprocess_params["return_language"] = return_language;
                forward_params["return_language"] = return_language;
            }

            // Parameter used in more than one place
            // in some models like whisper, the generation config has a `return_timestamps` key
            if (this.generation_config is not null && (this.generation_config as object).hasattr("return_timestamps"))
            {
                return_timestamps = return_timestamps ?? this.generation_config.return_timestamps;
            }

            if (return_timestamps is not null)
            {
                // Check whether we have a valid setting for return_timestamps and throw an error before we perform a forward pass
                if (this.type == "seq2seq" && return_timestamps is not null)
                {
                    throw new ValueError("We cannot return_timestamps yet on non-CTC models apart from Whisper!");
                }

                if (this.type == "ctc_with_lm" && return_timestamps != "word")
                {
                    throw new ValueError("CTC with LM can only predict word level timestamps, set `return_timestamps='word'`");
                }

                if (this.type == "ctc" && !ArrayHelper.GetArray("char", "word").Contains(return_timestamps))
                {
                    throw new ValueError("CTC can either predict character level timestamps, or word level timestamps. " +
                        "Set `return_timestamps='char'` or `return_timestamps='word'` as required.");
                }

                if (this.type == "seq2seq_whisper" && return_timestamps == "char")
                {
                    throw new ValueError("Whisper cannot return `char` timestamps, only word level or segment level timestamps. " +
                        "Use `return_timestamps='word'` or `return_timestamps=True` respectively.");
                }

                forward_params["return_timestamps"] = return_timestamps;
                postprocess_params["return_timestamps"] = return_timestamps;
            }

            return (preprocess_params, forward_params, postprocess_params);
        }

        public override IEnumerable<ModelOutput> preprocess(dynamic inputs, float chunk_length_s = 0.0f, dynamic stride_length_s = null, Dictionary<string, dynamic> preprocess_parameters = null)
        {
            if (inputs is string str)
            {
                //if (str.StartsWith("http://") || str.StartsWith("https://"))
                //{
                //    // We need to actually check for a real protocol, otherwise it's impossible to use a local file
                //    // like http_huggingface_co.png
                //    var response = await http.getResponse(str, follow_redirects: true);

                //    inputs = await response.Content.ReadAsByteArrayAsync();
                //}
                //else
                //{
                //    inputs = await File.ReadAllBytesAsync(str);
                //}
            }

            if (inputs is byte[] bytes)
            {
                //inputs = ffmpeg_read(bytes, this.feature_extractor.sampling_rate); ////to do
            }

            dynamic stride = null;
            var extra = new Dictionary<string, dynamic>();

            if (inputs is torch.Tensor tensor)
            {
                inputs = TorchHelper.Get2DimensonArray<float>(tensor.cpu());
            }

            if (!(inputs is NDArray or torch.Tensor))
            {
                throw new TypeError($"We expect a numpy ndarray or torch tensor as input, got `{(inputs)}`");
            }

            inputs = _to_mono(inputs);

            if (chunk_length_s > 0)
            {
                if (stride_length_s is null)
                {
                    stride_length_s = chunk_length_s / 6;
                }

                if (stride_length_s is int or float)
                {
                    stride_length_s = new float[] { stride_length_s, stride_length_s };
                }

                var align_to = this._align_to;

                var chunk_len = (long)(Math.Round(chunk_length_s * this.feature_extractor.sampling_rate / align_to) * align_to);
                var stride_left = (long)(Math.Round(stride_length_s[0] * this.feature_extractor.sampling_rate / align_to) * align_to);
                var stride_right = (long)(Math.Round(stride_length_s[1] * this.feature_extractor.sampling_rate / align_to) * align_to);

                if (chunk_len < stride_left + stride_right)
                {
                    throw new ValueError("Chunk length must be superior to stride length");
                }

                foreach (Dictionary<string, dynamic> item in chunk_iter(inputs, this.feature_extractor, chunk_len, stride_left, stride_right, this.dtype))
                {
                    var dict = new OrderedDictionary<string, dynamic>();

                    dict.update(item.ToOrdered());
                    dict.update(extra.ToOrdered());

                    yield return new ModelOutput(dict);
                }
            }
            else
            {
                Dictionary<string, dynamic> processed = null;

                if (this.type == "seq2seq_whisper" && inputs.shape[0] > this.feature_extractor.n_samples)
                {
                processed: this.feature_extractor.call(
                    inputs,
                    sampling_rate: this.feature_extractor.sampling_rate,
                    truncation: false,
                    padding: "longest",
                    return_tensors: "pt",
                    return_attention_mask: true
                );
                }
                else
                {
                    if (this.type == "seq2seq_whisper" && stride is null)
                    {
                        processed = this.feature_extractor.call(
                           inputs,
                           sampling_rate: this.feature_extractor.sampling_rate,
                           return_tensors: "pt",
                           return_attention_mask: true
                       );
                    }
                    else
                    {
                        processed = this.feature_extractor.call(
                           inputs,
                           sampling_rate: this.feature_extractor.sampling_rate,
                           return_tensors: "pt",
                           return_attention_mask: true
                       );
                    }
                }

                if (this.dtype is not null)
                {
                    if (processed is BatchFeature bf)
                    {
                        processed = bf.to(kwargs: new Dictionary<string, dynamic>() { { "dtype", this.dtype } });
                    }
                }

                if (stride is not null)
                {
                    if (this.type == "seq2seq")
                    {
                        throw new ValueError("Stride is only usable with CTC models, try removing it !");
                    }

                    processed["stride"] = stride;
                }

                var dict = new OrderedDictionary<string, dynamic>() { { "is_last", true } };
                dict.update(processed.ToOrdered());
                dict.update(extra.ToOrdered());

                yield return new ModelOutput(dict);
            }
        }

        public override dynamic postprocess(dynamic model_outputs, dynamic return_timestamps = null, bool? return_language = null, Dictionary<string, dynamic> decoder_kwargs = null)
        {
            bool is_return_timestamps = tokenization_whisper.is_return_timestamps(return_timestamps);

            // Optional return types
            var optional = new Dictionary<string, dynamic>();

            var final_items = new List<NDArray>();
            var key = this.type == "ctc_with_lm" ? "logits" : "tokens";
            dynamic stride = null;
            NDArray items = null;
            string text = null;

            foreach (var outputs in model_outputs)
            {
                if (outputs[key].dtype is ScalarType.Float16 or ScalarType.BFloat16)
                {
                    items = outputs[key].to(torch.float32).numpy(); ////to do
                }
                else
                {
                    items = outputs[key].numpy();  ////to do
                }

                stride = outputs.get("stride", null);

                if (stride is not null && ArrayHelper.GetArray("ctc", "ctc_with_lm").Contains(this.type))
                {
                    var total_n = stride.Item1;
                    var left = stride.Item2;
                    var right = stride.Item3;

                    // Total_n might be < logits.shape[1]
                    // because of padding, that's why
                    // we need to reconstruct this information
                    // This won't work with left padding (which doesn't exist right now)
                    var right_n = total_n - right;
                    items = items[":", $"{left}:{right_n}"];
                }

                final_items.Add(items);
            }

            if (stride is not null && this.type == "seq2seq")
            {
                items = _find_longest_common_sequence(final_items, this.tokenizer);
            }
            else if (this.type == "seq2seq_whisper")
            {
                var time_precision = this.feature_extractor.chunk_length / this.model.config.max_source_positions;

                // Send the chunking back to seconds, it's easier to handle in whisper
                var sampling_rate = this.feature_extractor.sampling_rate;

                foreach (var output in model_outputs)
                {
                    if (output.ContainsKey("stride"))
                    {
                        var _stride = output["stride"];
                        var chunk_len = _stride.Item1;
                        var stride_left = _stride.Item2;
                        var stride_right = _stride.Item3;

                        // Go back in seconds
                        chunk_len /= sampling_rate;
                        stride_left /= sampling_rate;
                        stride_right /= sampling_rate;

                        output["stride"] = (chunk_len, stride_left, stride_right);
                    }
                }

                // Since Whisper's generate() strips init tokens (including the language token)
                // from the output, we need to re-prepend the detected language token so that
                // _decode_asr can find it and populate the language field in chunks.
                if (return_language == true)
                {
                    foreach (var output in model_outputs)
                    {
                        if (output.ContainsKey("lang_id"))
                        {
                            var lang_id = output["lang_id"];

                            if (lang_id.dim() == 0)
                            {
                                lang_id = lang_id.unsqueeze(0);
                            }

                            var lang_token = lang_id.unsqueeze(0).to(dtype: output["tokens"].dtype);

                            output["tokens"] = torch.cat([lang_token, output["tokens"]], dim: -1);
                        }
                    }
                }

                var decoded = (this.tokenizer as WhisperTokenizer)._decode_asr(
                    model_outputs,
                    return_timestamps: return_timestamps,
                    return_language: return_language,
                    time_precision: time_precision
                );

                text = decoded.Item1;
                optional = decoded.Item2;
            }
            else
            {
                items = np.concatenate(final_items.ToArray(), axis: 1);
                items = items.squeeze(0);
            }

            dynamic offsets = null;

            if (this.type == "ctc_with_lm")
            {
                if (decoder_kwargs is null)
                {
                    decoder_kwargs = new Dictionary<string, dynamic>();
                }

                var beams = this.decoder.decode_beams(items, decoder_kwargs); ////to do

                text = beams[0][0];

                if (is_return_timestamps)
                {
                    // Simply cast from pyctcdecode format to wav2vec2 format to leverage
                    // pre-existing code later
                    Dictionary<string, (float, float)> chunk_offset = beams[0][2];
                    offsets = new List<Dictionary<string, dynamic>>();

                    foreach (var item in chunk_offset)
                    {
                        var word = item.Key;
                        var (start_offset, end_offset) = item.Value;

                        offsets.Add(new Dictionary<string, dynamic>() { { "word", word }, { "start_offset", start_offset }, { "end_offset", end_offset } });
                    }
                }
            }
            else if (this.type != "seq2seq_whisper")
            {
                var skip_special_tokens = this.type != "ctc";

                // CTC collapses consecutive identical tokens (a token repeated across frames is one emission); the
                // Parakeet transducers ("tdt") emit each token explicitly and must keep legitimate repeats.
                var decode_kwargs = this.type == "tdt" ? new Dictionary<string, dynamic>() { { "group_tokens", false } } : new Dictionary<string, dynamic>();
                text = this.tokenizer.decode(items, skip_special_tokens: skip_special_tokens, kwargs: decode_kwargs).FirstOrDefault();

                if (is_return_timestamps)
                {
                    offsets = this.tokenizer.decode(items, skip_special_tokens: skip_special_tokens, output_char_offsets: true, decode_kwargs).FirstOrDefault()["char_offsets"];

                    if (return_timestamps == "word")
                    {
                        offsets = this.tokenizer._get_word_offsets(offsets, this.tokenizer.replace_word_delimiter_char);
                    }
                }
            }

            if (is_return_timestamps && !ArrayHelper.GetArray("seq2seq", "seq2seq_whisper").Contains(this.type))
            {
                var chunks = new List<Dictionary<string, dynamic>>();
                var align_to = this._align_to;

                foreach (var item in offsets)
                {
                    var start = item["start_offset"] * align_to;
                    start /= this.feature_extractor.sampling_rate;

                    var stop = item["end_offset"] * align_to;
                    stop /= this.feature_extractor.sampling_rate;

                    chunks.Add(new Dictionary<string, dynamic>() { { "text", item[return_timestamps] }, { "timestamp", (start, stop) } });
                }

                optional["chunks"] = chunks;
            }

            var extra = new Dictionary<string, dynamic>();

            foreach (var output in model_outputs)
            {
                output.pop("tokens", null);
                output.pop("logits", null);
                output.pop("is_last", null);
                output.pop("stride", null);
                output.pop("token_timestamps", null);
                output.pop("lang_id", null);

                foreach (var (k, v) in output as Dictionary<string, dynamic>)
                {
                    if (!extra.ContainsKey(k))
                    {
                        extra[k] = new List<dynamic>();
                    }

                    extra[k].Add(v);
                }
            }

            var result = new Dictionary<string, dynamic> { { "text", text } };

            result.update(optional);
            result.update(extra);

            return result;
        }

        private NDArray _find_longest_common_sequence(List<NDArray> sequences, PreTrainedTokenizerBase tokenizer)
        {
            // TODO  Use a faster algorithm this can probably be done in O(n)
            // using suffix array.
            // It might be tedious to do because of fault tolerance.
            // We actually have a really good property which is that the total sequence
            // MUST be those subsequences in order.
            // Also the algorithm should be more tolerant to errors.
            var sequence = TorchHelper.GetInt32Array(sequences[0][0].tolist()).Where(tok_id => !tokenizer.all_special_ids.Contains(tok_id)).ToList();

            foreach (var new_seq in sequences.Skip(1))
            {
                var new_sequence = TorchHelper.GetInt32Array(new_seq[0].tolist()).Where(tok_id => !tokenizer.all_special_ids.Contains(tok_id)).ToList();

                var index = 0;
                var max_ = 0.0f;

                foreach (var i in RangeHelper.GetRange(1, new_sequence.Count + 1))
                {
                    // epsilon to favor long perfect matches
                    var eps = i / 10000.0f;
                    var matches = np.sum(np.array(sequence.TakeLast(i).ToArray()).Equals(np.array(new_sequence.Take(i).ToArray()))).item<int>();
                    var matching = matches / i + eps;

                    if (matches > 1 && matching > max_)
                    {
                        index = i;
                        max_ = matching;
                    }
                }

                sequence.AddRange(new_sequence.Skip(index));
            }

            return np.array(sequence);
        }

        protected override ModelOutput _forward(ModelOutput model_inputs, dynamic return_timestamps = null, bool? return_language = null, Dictionary<string, dynamic> generate_kwargs = null)
        {
            var attention_mask = model_inputs.pop<torch.Tensor>("attention_mask", null);
            var stride = model_inputs.pop<int?>("stride", null);
            var num_frames = model_inputs.pop<int?>("num_frames", null);
            var is_last = model_inputs.pop<bool>("is_last");

            if (stride is not null && num_frames is not null)
            {
                throw new ValueError("num_frames must be used only when stride is None");
            }

            dynamic inputs = null;
            Dictionary<string, dynamic> @out = null;

            if (ArrayHelper.GetArray("seq2seq", "seq2seq_whisper").Contains(this.type))
            {
                // Consume values so we can let extra information flow freely through
                // the pipeline (important for `partial` in microphone)
                if (model_inputs.ContainsKey("input_features"))
                {
                    inputs = model_inputs.pop<dynamic>("input_features");
                }
                else if (model_inputs.ContainsKey("input_values"))
                {
                    inputs = model_inputs.pop<dynamic>("input_values");
                }
                else
                {
                    throw new ValueError("Seq2Seq speech recognition model requires either a " +
                        $"`input_features` or `input_values` key, but only has {model_inputs.Keys.ToFridenlyString()}");
                }

                // custom processing for Whisper timestamps and word-level timestamps
                return_timestamps = return_timestamps is null ? (this.generation_config as object).getattr<dynamic>("return_timestamps", null) : return_timestamps;

                if ((generic.isTrueValue(return_timestamps) || (return_timestamps is string && return_timestamps is not null))
                    && this.type == "seq2seq_whisper")
                {
                    generate_kwargs["return_timestamps"] = return_timestamps is not null && return_timestamps.ToString().ToLower() != "false";

                    if (return_timestamps.ToString() == "word")
                    {
                        generate_kwargs["return_token_timestamps"] = true;
                        generate_kwargs["return_segments"] = true;
                    }
                }

                // User-defined `generation_config` passed to the pipeline call take precedence
                if (!generate_kwargs.ContainsKey("generation_config"))
                {
                    generate_kwargs["generation_config"] = this.generation_config;
                }

                var main_input_name = this.model.main_input_name ?? "inputs";

                generate_kwargs.update(new Dictionary<string, dynamic>() {
                    {main_input_name , inputs },
                    {"attention_mask", attention_mask }
                });

                // When return_language is requested, use return_segments to retrieve
                // the full generated sequences (including init tokens with the language token)
                // since generate() strips them from the main output.
                if (return_language == true && this.type == "seq2seq_whisper")
                {
                    generate_kwargs["return_segments"] = true;
                }

                Dictionary<string, dynamic> tokens = null;

                if (this.model is WhisperForConditionalGeneration whisper)
                {
                    MethodInfo methodInfo = MethodHelper.GetMethod(whisper.generationMixin.GetType(), "generate");

                    generate_kwargs["gmodel"] = new GenerativePreTrainedModel()
                    {
                        model = whisper,
                        device = this.device
                    };

                    var kwargs  = new Dictionary<string, dynamic>();

                    kwargs.update(generate_kwargs);

                    generate_kwargs["kwargs"] = kwargs;

                    tokens = MethodHelper.Invoke(methodInfo, whisper.generationMixin, generate_kwargs);
                }
                else
                {
                    throw new NotImplementedException();
                }

                // whisper longform generation stores timestamps in "segments"
                if (return_timestamps == "word" && this.type == "seq2seq_whisper")
                {
                    if (!tokens.ContainsKey("segments"))
                    {
                        @out = new Dictionary<string, dynamic>() { { "tokens", tokens["sequences"] }, { "token_timestamps", tokens["token_timestamps"] } };
                    }
                    else
                    {
                        var token_timestamps = (tokens["segments"] as List<List<dynamic>>).Select(segment_list => torch.cat(segment_list.Select(segment => segment["token_timestamps"] as torch.Tensor).ToArray())).ToList();
                        @out = new Dictionary<string, dynamic>() { { "tokens", tokens["sequences"] }, { "token_timestamps", token_timestamps } };
                    }
                }
                else if (ObjectHelper.IsDictionary(tokens) && tokens.ContainsKey("sequences"))
                {
                    @out = new Dictionary<string, dynamic>() { { "tokens", tokens["sequences"] } };
                }
                else
                {
                    @out = new Dictionary<string, dynamic>() { { "tokens", tokens } };
                }

                if (this.type == "seq2seq_whisper")
                {
                    if (stride is not null)
                    {
                        @out["stride"] = stride;
                    }

                    if (return_language == true && ObjectHelper.IsDictionary(tokens) && tokens.ContainsKey("segments"))
                    {
                        // Extract the language token from the full unstripped sequence
                        // stored in segments[batch][segment]["result"]. The result is either
                        // a 1D tensor (full sequence) or a dict with a "sequences" key.
                        var segments = tokens["segments"];

                        if (segments.HasValue() && segments[0].HasValue())
                        {
                            var result = segments[0][0]["result"];
                            var full_seq = ObjectHelper.IsDictionary(result) ? result["sequences"] : result;

                            var gen_config = generate_kwargs.get<dynamic>("generation_config", this.generation_config as object);

                            HashSet<int> lang_ids = new HashSet<int>();

                            if (gen_config.hasattr("lang_to_id"))
                            {
                                lang_ids = gen_config.lang_to_id.Values.ToHashSet();
                            }

                            foreach (int token_id in full_seq.tolist()) ////to do
                            {
                                if (lang_ids.Contains(token_id))
                                {
                                    @out["lang_id"] = torch.tensor([token_id]);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            else if (ArrayHelper.GetArray("ctc", "ctc_with_lm").Contains(this.type))
            {
                inputs = new Dictionary<string, dynamic>()
                {
                    { this.model.main_input_name, model_inputs.pop<dynamic>(this.model.main_input_name) },
                    { "attention_mask", attention_mask }
                };

                MethodInfo methodInfo = MethodHelper.GetMethod(this.model.GetType(), "forward");

                var outputs = MethodHelper.Invoke(methodInfo, this.model, inputs);
                var logits = outputs.logits;

                if (this.type == "ctc_with_lm")
                {
                    @out = new Dictionary<string, dynamic>() { { "logits", logits } };
                }
                else
                {
                    @out = new Dictionary<string, dynamic>() { { "tokens", logits.argmax(dim: -1) } };
                }

                if (stride is not null)
                {
                    // Send stride to `postprocess`.
                    // it needs to be handled there where
                    // the pieces are to be concatenated.
                    var ratio = 1.0f / this._align_to;

                    if (ObjectHelper.IsListOrTuple(stride))
                    {
                        @out["stride"] = rescale_stride(new List<dynamic>() { stride }, ratio)[0];
                    }
                    else
                    {
                        @out["stride"] = rescale_stride(stride, ratio);
                    }
                }
            }
            else if (this.type == "tdt")
            {
                #region ////to do
                //inputs = new Dictionary<string, dynamic>()
                //{
                //    { this.model.main_input_name, model_inputs.pop(this.model.main_input_name) }
                //};

                //if (model_inputs.ContainsKey("attention_mask"))
                //{
                //    inputs["attention_mask"] = model_inputs.pop("attention_mask");
                //}

                //var outputs = this.model.generate(**inputs);
                //@out = new Dictionary<string, dynamic>() { { "tokens", outputs.sequences } }; 
                #endregion
            }
            else
            {
                throw new ValueError($"Unsupported model type {this.type}.");
            }

            // Leftover
            var extra = model_inputs.ToDictionary();

            var dict = new Dictionary<string, dynamic>() { { "is_last", is_last } };
            dict.update(@out);
            dict.update(extra);

            ModelOutput output = new ModelOutput();

            foreach (var item in dict)
            {
                output.Add(item.Key, item.Value);
            }

            return output;
        }

        /// <summary>
        /// Rescales the stride values from audio space to tokens/logits space.
        /// </summary>
        /// <param name="stride"></param>
        /// <param name="ratio"></param>
        /// <returns></returns>
        public List<(int, dynamic, dynamic)> rescale_stride(dynamic stride, float ratio)
        {
            var new_strides = new List<(int, dynamic, dynamic)>();

            foreach (var item in stride)
            {
                var input_n = stride.Item1;
                var left = stride.Item2;
                var right = stride.Item3;

                var token_n = (int)(Math.Round(input_n * ratio));

                left = (int)(Math.Round(left / input_n * token_n));
                right = (int)(Math.Round(right / input_n * token_n));

                var new_stride = (token_n, left, right);

                new_strides.Add(new_stride);
            }

            return new_strides;
        }

        public IEnumerable<Dictionary<string, dynamic>> chunk_iter(dynamic inputs, dynamic feature_extractor, long chunk_len, long stride_left, long stride_right, ScalarType? dtype = null)
        {
            long inputs_len = inputs.shape[0];
            var step = chunk_len - stride_left - stride_right;

            foreach (var chunk_start_idx in RangeHelper.GetRange(0, (int)inputs_len, (int)step))
            {
                var chunk_end_idx = chunk_start_idx + chunk_len;
                var chunk = inputs[chunk_start_idx: chunk_end_idx];

                Dictionary<string, dynamic> processed = feature_extractor.call(chunk,
                        sampling_rate: feature_extractor.sampling_rate,
                        return_tensors: "pt",
                        return_attention_mask: true
                        );

                if (dtype is not null)
                {
                    if (processed is BatchFeature bf)
                    {
                        processed = bf.to(kwargs: new Dictionary<string, dynamic>() { { "dtype", dtype } });
                    }
                }

                var _stride_left = chunk_start_idx == 0 ? 0 : stride_left;
                var is_last = chunk_end_idx >= inputs_len;
                var _stride_right = is_last ? 0 : stride_right;

                chunk_len = chunk.shape[0];
                var stride = (chunk_len, _stride_left, _stride_right);

                if (chunk.shape[0] > _stride_left)
                {
                    var dict = new Dictionary<string, dynamic> { { "is_last", is_last }, { "stride", stride } };

                    dict.update(processed);

                    yield return dict;
                }

                if (is_last)
                {
                    break;
                }
            }
        }

        /// <summary>
        /// Reduce a waveform to a single channel, or refuse when the layout is ambiguous.
        /// 
        /// The pipeline reads audio as `(channels, samples)`, which is what torchcodec returns
        /// and what `datasets` returned before 4.0.Anything else is rejected rather than
        /// guessed at: the shape alone cannot distinguish two-channel audio from a two-sample
        /// recording, and averaging the wrong axis produces a silently wrong transcription
        /// instead of an error.
        /// </summary>
        /// <param name="inputs"></param>
        /// <returns></returns>
        private dynamic _to_mono(dynamic inputs)
        {
            if (inputs.ndim == 1)
            {
                return inputs;
            }

            if (inputs.ndim != 2)
            {
                throw new ValueError("AutomaticSpeechRecognitionPipeline expects mono audio shaped `(samples,)` or " +
                    $"multi-channel audio shaped `(channels, samples)`, got {inputs.ndim} dimensions " +
                    $"with shape {inputs.shape.ToFridenlyString()}.");
            }

            var num_channels = inputs.shape[0];

            if (num_channels > 2)
            {
                throw new ValueError("AutomaticSpeechRecognitionPipeline reads axis 0 as channels, and it has size " +
                                    $"{num_channels} in the input of shape {inputs.shape.ToFridenlyString()}. If this array is " +
                                    "channels-last `(samples, channels)`, which is what `soundfile.read`, " +
                                    "`librosa.load(mono=False)` and `scipy.io.wavfile.read` return, transpose it " +
                                    "first. If it genuinely has more than 2 channels, downmix it to mono yourself " +
                                    "so the weighting is yours to choose.");
            }

            if (inputs is torch.Tensor tensor)
            {
                return tensor.mean();
            }
            else if (inputs is NDArray nd)
            {
                return nd.mean(axis: 0);
            }

            return inputs;
        }
    }
}
