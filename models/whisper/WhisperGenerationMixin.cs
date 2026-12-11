using NumSharp;
using SharpUtility.Extension;
using SharpUtility.Helper;
using TorchSharp;
using TorchSharpUtility.Helper;
using TransformersSharp.cache_utils;
using TransformersSharp.Extension;
using TransformersSharp.generation.configuration_utils;
using TransformersSharp.generation.logits_process;
using TransformersSharp.generation.stopping_criteria;
using TransformersSharp.generation.streamers;
using TransformersSharp.generation.utils;
using TransformersSharp.Helper;
using TransformersSharp.modeling_outputs;
using TransformersSharp.modeling_utils;
using TransformersSharp.typing;
using TransformersSharp.utils;
using static TorchSharp.torch;
using RuntimeError = PyException.common.RuntimeError;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.models.whisper
{
    public class WhisperGenerationMixin : GenerationMixin
    {
        public override PreTrainedModel model { get; set; }
        public WhisperConfig config { get; set; }

        public WhisperGenerationMixin(WhisperModel model, WhisperConfig config)
        {
            this.model = model;
            this.config = config;
        }

        public override Dictionary<string,dynamic> generate(GenerativePreTrainedModel gmodel,
                                torch.Tensor input_features = null,
                                GenerationConfig generation_config = null,
                                LogitsProcessorList logits_processor = null,
                                StoppingCriteriaList stopping_criteria = null,
                                Func<int, torch.Tensor, List<int>> prefix_allowed_tokens_fn = null,
                                bool? synced_gpus = false,
                                PreTrainedModel assistant_model = null,
                                BaseStreamer streamer = null,
                                torch.Tensor negative_prompt_ids = null,
                                torch.Tensor negative_prompt_attention_mask = null,
                                dynamic custom_generate = null,
                                Dictionary<string, dynamic> kwargs = null                               
                             )
        {
            kwargs ??= new Dictionary<string, dynamic>();

            dynamic return_timestamps = kwargs.get<dynamic>("return_timestamps");
            string task = kwargs.get<string>("task");
            dynamic language = kwargs.get<dynamic>("language");
            bool? is_multilingual = kwargs.get<bool?>("is_multilingual");
            torch.Tensor prompt_ids = kwargs.get<torch.Tensor>("prompt_ids");
            string prompt_condition_type = kwargs.get<string>("prompt_condition_type");
            bool? condition_on_prev_tokens = kwargs.get<bool?>("condition_on_prev_tokens");
            dynamic temperature = kwargs.get<dynamic>("temperature");
            float? compression_ratio_threshold = kwargs.get<float?>("compression_ratio_threshold");
            float? logprob_threshold = kwargs.get<float?>("logprob_threshold");
            float? no_speech_threshold = kwargs.get<float?>("no_speech_threshold");
            long? num_segment_frames = kwargs.get<long?>("num_segment_frames");
            torch.Tensor attention_mask = kwargs.get<torch.Tensor>("attention_mask");
            float time_precision = kwargs.get<float>("time_precision", 0.02f);
            float time_precision_features = kwargs.get<float>("time_precision_features", 0.01f);
            bool? return_token_timestamps = kwargs.get<bool?>("return_token_timestamps", null);
            bool return_segments = kwargs.get<bool>("return_segments");
            bool? return_dict_in_generate = kwargs.get<bool?>("return_dict_in_generate");
            bool? force_unique_generate_call = kwargs.get<bool?>("force_unique_generate_call");
            Action<torch.Tensor> monitor_progress = kwargs.get<Action<torch.Tensor>>("monitor_progress");

            (generation_config, kwargs) = this._prepare_generation_config(gmodel, generation_config, kwargs); ////????
            
            // 2. set global generate variables
            var input_stride = (this.model as WhisperModel).encoder.conv1.stride[0] * (this.model as WhisperModel).encoder.conv2.stride[0];
            num_segment_frames = input_stride * this.config.max_source_positions;
            var (batch_size, total_input_frames) = this._retrieve_total_input_frames(input_features: input_features, input_stride: input_stride, kwargs: kwargs);
            var is_shortform = total_input_frames <= num_segment_frames;

            // 3. Make sure generation config is correctly set
            // Make sure the generation config is correctly set depending on whether timestamps are to be returned or not
            return_dict_in_generate = this._set_return_outputs(return_dict_in_generate: return_dict_in_generate,
                    return_token_timestamps: return_token_timestamps,
                    logprob_threshold: logprob_threshold,
                    generation_config: generation_config
                );

            var timestamp_begin = this._set_return_timestamps(return_timestamps: return_timestamps, is_shortform: is_shortform, generation_config: generation_config);

            this._set_language_and_task(language: language, task: task, is_multilingual: is_multilingual, generation_config: generation_config);

            this._set_num_frames(return_token_timestamps: return_token_timestamps, generation_config: generation_config,
                                attention_mask: attention_mask, kwargs: kwargs);

            this._set_thresholds_and_condition(generation_config: generation_config, logprob_threshold: logprob_threshold,
                                compression_ratio_threshold: compression_ratio_threshold, no_speech_threshold: no_speech_threshold,
                                condition_on_prev_tokens: condition_on_prev_tokens);

            this._set_prompt_condition_type(generation_config: generation_config, prompt_condition_type: prompt_condition_type);

            // pass this.config for backward compatibility
            var init_tokens = this._retrieve_init_tokens(gmodel,
                                input_features,
                                batch_size: batch_size,
                                generation_config: generation_config,
                                config: this.config,
                                num_segment_frames: num_segment_frames,
                                kwargs: kwargs
                            );

            // passing `decoder_input_ids` is deprecated - the only exception is for assisted generation
            // where the input ids are handled explicitly by the generate method
            this._check_decoder_input_ids(kwargs: kwargs);

            // `output_attentions` is deprecated - we force eager attention if this feature is
            // indirectly requested, e.g. through return_token_timestamps
            if (return_token_timestamps == true)
            {
                gmodel.model.config.attn_implementation = "eager";
            }

            // 3. Retrieve logits processors
            var device = kwargs.ContainsKey("encoder_outputs") ? kwargs["encoder_outputs"][0].device : input_features.device;
            long begin_index = init_tokens.shape[1];

            var num_beams = kwargs.get("num_beams", generation_config.num_beams ?? 1);

            if (kwargs.ContainsKey("assistant_model"))
            {
                // speculative decoding: the model should be able to return eos token
                generation_config.begin_suppress_tokens = null;
            }

            logits_processor = this._retrieve_logit_processors(generation_config: generation_config,
                                logits_processor: logits_processor,
                                begin_index: begin_index,  // begin index is index of first generated decoder token
                                num_beams: num_beams,
                                device: device);

            // 4 Set and retrieve global generation variables
            this._set_condition_on_prev_tokens(condition_on_prev_tokens: condition_on_prev_tokens, generation_config: generation_config);

            List<dynamic> temperatures = !ObjectHelper.IsListOrTuple(temperature) ? new List<dynamic> { temperature } : temperature as List<dynamic>;
            temperature = temperatures[0];

            var (max_frames, seek) = this._retrieve_max_frames_and_seek(
                                    batch_size: batch_size,
                                    attention_mask: attention_mask,
                                    total_input_frames: total_input_frames,
                                    is_shortform: is_shortform);

            // 5 Prepare running variables, list for generation
            var num_return_sequences = generation_config.num_return_sequences;

            List<int> batch_idx_map = null;
            long cur_bsz = 0;
            bool?[] do_condition_on_prev_tokens = null;

            (batch_idx_map, cur_bsz, input_features, seek, max_frames, init_tokens, do_condition_on_prev_tokens)
             = this._expand_variables_for_generation(
                    input_features: input_features,
                    seek: seek,
                    max_frames: max_frames,
                    init_tokens: init_tokens,
                    batch_size: batch_size,
                    condition_on_prev_tokens: condition_on_prev_tokens,
                    generation_config: generation_config
                );

            var current_segments = this._prepare_segments(
                                    prompt_ids: prompt_ids,
                                    batch_size: cur_bsz,
                                    generation_config: generation_config
                                );

            // 5bis speculative decoding: ensure the assistant model does only one call to generate and therefore returns decoder input token ids and eos token id
            // we set a flag in the generation config to force the model to make only one call to generate and return the decoder input token ids and eos token id
            if (kwargs.ContainsKey("assistant_model"))
            {
                assistant_model.generationMixin.generation_config.force_unique_generate_call = true;
            }

            if (force_unique_generate_call is null)
            {
                if (generation_config.hasattr("force_unique_generate_call"))
                {
                    force_unique_generate_call = generation_config.getattr<bool?>("force_unique_generate_call");
                }
                else if (this.generation_config.hasattr("force_unique_generate_call"))
                {
                    force_unique_generate_call = this.generation_config.getattr<bool?>("force_unique_generate_call");
                }
                else
                {
                    force_unique_generate_call = false;
                }
            }

            List<Dictionary<string, dynamic>> seek_outputs = null;
            System.Type model_output_type = null;

            // 6 Transcribe audio until we reach the end of all input audios
            while ((seek < max_frames).any().item<bool>())
            {
                if (monitor_progress is not null)
                {
                    monitor_progress(torch.stack([seek, max_frames], dim: 1));
                }

                // 6.1 NOTE: When in longform transcription mode and batch size > 1 we need to dynamically reduce the batch size during the loop
                // in case one audio finished earlier than another one. Thus, we need to keep a table of "previous-index-2-current-index" in order
                // to know which original audio is being decoded
                // Set updated index map, duration of previously decoded chunks and number of max frames of current decoding chunk
                (input_features, cur_bsz, batch_idx_map) = this._maybe_reduce_batch(
                                                            input_features: input_features,
                                                            seek: seek,
                                                            max_frames: max_frames,
                                                            cur_bsz: cur_bsz,
                                                            batch_idx_map: batch_idx_map
                                                        );

                var time_offset = seek.to(device.type == DeviceType.MPS ? torch.float32 : torch.float64) * time_precision / input_stride;
                var seek_num_frames = (max_frames - seek).clamp(max: num_segment_frames);

                // 6.2 cut out next 30s segment from input features
                var segment_input = this._get_input_segment(
                                    input_features: input_features,
                                    seek: seek,
                                    seek_num_frames: seek_num_frames,
                                    num_segment_frames: num_segment_frames,
                                    cur_bsz: cur_bsz,
                                    batch_idx_map: batch_idx_map
                                );

                // 6.3 prepare decoder input ids
                var suppress_tokens = _get_attr_from_logit_processors(logits_processor, typeof(SuppressTokensLogitsProcessor), "suppress_tokens");

                torch.Tensor decoder_input_ids = null;

                var result = this._prepare_decoder_input_ids(
                                                cur_bsz: cur_bsz,
                                                init_tokens: init_tokens,
                                                current_segments: current_segments,
                                                batch_idx_map: batch_idx_map,
                                                do_condition_on_prev_tokens: do_condition_on_prev_tokens,
                                                prompt_ids: prompt_ids,
                                                generation_config: generation_config,
                                                config: this.config,
                                                device: init_tokens.device,
                                                suppress_tokens: suppress_tokens,
                                                timestamp_begin: timestamp_begin,
                                                kwargs: kwargs
                                            );

                decoder_input_ids = result.Item1;
                kwargs = result.Item2;

                // 6.4 set max new tokens or max length
                this._set_max_new_tokens_and_length(
                        config: this.config,
                        decoder_input_ids: decoder_input_ids,
                        generation_config: generation_config
                    );

                // 6.5 Set current `begin_index` for all logit processors
                if (logits_processor is not null)
                {
                    foreach (var proc in logits_processor)
                    {
                        if (proc.hasattr("begin_index"))
                        {
                            proc.setattr("begin_index", decoder_input_ids.shape.LastOrDefault());
                        }
                    }
                }

                // 6.6 Run generate with fallback
                var fallback
                    = this.generate_with_fallback(gmodel,
                    segment_input: segment_input,
                    decoder_input_ids: decoder_input_ids,
                    cur_bsz: cur_bsz,
                    seek: seek,
                    batch_idx_map: batch_idx_map,
                    temperatures: temperatures,
                    generation_config: generation_config,
                    logits_processor: logits_processor,
                    stopping_criteria: stopping_criteria,
                    prefix_allowed_tokens_fn: prefix_allowed_tokens_fn,
                    synced_gpus: synced_gpus,
                    return_token_timestamps: return_token_timestamps,
                    do_condition_on_prev_tokens: do_condition_on_prev_tokens,
                    is_shortform: is_shortform,
                    batch_size: batch_size,
                    attention_mask: attention_mask,
                    kwargs: kwargs
                );

                dynamic seek_sequences = fallback.Item1;
                seek_outputs = fallback.Item2;
                List<bool> should_skip = fallback.Item3;
                do_condition_on_prev_tokens = fallback.Item4;
                model_output_type = fallback.Item5;

                // 6.7 In every generated sequence, split by timestamp tokens and extract segments
                int i = 0;

                foreach (var seek_sequence in seek_sequences)
                {
                    var prev_i = batch_idx_map[i];

                    if (should_skip[i])
                    {
                        seek[prev_i] += seek_num_frames[prev_i];
                        break;
                    }

                    var segmentResult = this._retrieve_segment(
                                            seek_sequence: seek_sequence,
                                            seek_outputs: seek_outputs,
                                            time_offset: time_offset,
                                            timestamp_begin: timestamp_begin,
                                            seek_num_frames: seek_num_frames,
                                            time_precision: time_precision,
                                            time_precision_features: time_precision_features,
                                            input_stride: input_stride,
                                            prev_idx: prev_i,
                                            idx: i,
                                            return_token_timestamps: return_token_timestamps,
                                            decoder_input_ids: decoder_input_ids
                                        );
                    List<Dictionary<string, dynamic>> segments = segmentResult.Item1;
                    torch.Tensor segment_offset = segmentResult.Item2;

                    seek[prev_i] += segment_offset;

                    current_segments[prev_i].AddRange(segments);

                    i++;
                }

                if (force_unique_generate_call == true)
                {
                    break;
                }
            }

            // 7. Once all segments are added to the list of all segments, called `current_segments`, we extract the predicted
            // output tokens from the list of dicts. If we use batch size > 1, we make sure to pad the output
            var final_segments = (prompt_ids is not null && generation_config.prompt_condition_type == "first-segment")
                ? current_segments.Select(x => x.Skip(1).ToList()).ToList()
                : current_segments;

            Dictionary<string, dynamic> outputs = null;

            // if return_dict_in_generate=True and we forced a unique call to generate or return_timestamps=False, meaning we are sure only one call to generate has been made,
            // -> we can return a ModelOutput
            // otherwise, return_dict_in_generate is applied in the 'result' of each segment in final_segments
            if (return_dict_in_generate == true
                && generation_config.return_dict_in_generate == true
                && (force_unique_generate_call == true || return_timestamps != true))
            {
                // only one call to generate_with_fallback, we can return a ModelOutput
                outputs = this._stack_split_outputs(seek_outputs, model_output_type, this.model.device, kwargs);

                if (num_return_sequences > 1)
                {
                    if (outputs.ContainsKey("encoder_attentions") && outputs["encoder_attentions"] is not null)
                    {
                        outputs["encoder_attentions"] = RangeHelper.GetRange((int)LengthHelper.GetLength(outputs["encoder_attentions"]))
                            .Select(i => outputs["encoder_attentions"][i][$"::{num_return_sequences}"]).ToList();
                    }

                    if (outputs.ContainsKey("encoder_hidden_states") && outputs["encoder_hidden_states"] is not null)
                    {
                        outputs["encoder_hidden_states"] = RangeHelper.GetRange((int)LengthHelper.GetLength(outputs["encoder_hidden_states"]))
                            .Select(i => outputs["encoder_hidden_states"][i][$"::{num_return_sequences}"]).ToList();
                    }
                }

                return outputs;
            }

            var padded_outputs = generation_whisper._pad_to_max_length(
                                current_segments: final_segments,
                                pad_token_id: generation_config.pad_token_id,
                                device: this.model.device,
                                padding_side: "right",
                                return_token_timestamps: return_token_timestamps ?? false,
                                force_unique_generate_call: force_unique_generate_call
                            );

            if(return_dict_in_generate == true && generation_config.return_dict_in_generate == true)
            {
                LogHelper.LogWarnning("You have passed `return_dict_in_generate=True` and `return_timestamps=True`, this automatically sets `return_segments=True` to access the results of the underlying calls to GenerationMixin's generate in the returned `segments`.");

                return_segments = true;
            }
            else if(!return_segments && return_token_timestamps!=true)
            {
                return padded_outputs.Item1;
            }

            if(return_token_timestamps == true)
            {
                var sequences = padded_outputs.Item1;
                var token_timestamps = padded_outputs.Item2;

                outputs = new Dictionary<string, dynamic>()
                {
                    { "sequences", sequences },
                    { "token_timestamps", token_timestamps }
                };
            }
            else
            {
                var sequences = padded_outputs;
                outputs = new Dictionary<string, dynamic>()
                {
                    { "sequences", sequences }
                };
            }

            return outputs;
        }

        private Dictionary<string, dynamic> _stack_split_outputs(List<Dictionary<string, dynamic>> seek_outputs, System.Type model_output_type, Device device, Dictionary<string, dynamic> kwargs)
        {
            // Stack back seek_outputs tensors after splitting them with the split_by_batch_index method
            var outputs = new Dictionary<string, dynamic>();

            foreach (string key in seek_outputs[0].Keys)
            {
                if (ArrayHelper.GetArray("sequences", "beam_indices", "token_timestamps").Contains(key))
                {
                    outputs[key] = torch.stack(seek_outputs.Select(v => v[key] as torch.Tensor).ToArray(), dim: 0).to(device);
                }
                else if (ArrayHelper.GetArray("scores", "encoder_attentions", "encoder_hidden_states", "logits").Contains(key))
                {
                    outputs[key] = RangeHelper.GetRange((int)LengthHelper.GetLength(seek_outputs[0][key]))
                                   .Select(i => torch.stack(seek_outputs.Select(v => v[key][i] as torch.Tensor)).to(device)).ToList();
                }
                else if (key == "sequences_scores")
                {
                    outputs[key] = torch.stack(seek_outputs.Select(v => v[key] as torch.Tensor), dim: 0).to(device);
                }
                else if (ArrayHelper.GetArray("decoder_attentions", "decoder_hidden_states", "cross_attentions").Contains(key))
                {
                    var list = new List<torch.Tensor>();

                    foreach (int i in RangeHelper.GetRange(LengthHelper.GetLength(seek_outputs[0][key])))
                    {
                        foreach (int j in RangeHelper.GetRange(LengthHelper.GetLength(seek_outputs[0][key][0])))
                        {
                            list.Add(torch.stack(seek_outputs.Select(v => v[key][i][j] as torch.Tensor)).squeeze(1).to(device));
                        }
                    }

                    outputs[key] = list;
                }
                else if (key == "past_key_values")
                {
                    if (seek_outputs[0][key] is not null)
                    {
                        var all_past_key_values = new List<List<torch.Tensor>>();
                        string[] sub_keys = ["keys", "values"];
                        string[] sub_caches = ["self_attention_cache", "cross_attention_cache"];

                        foreach (int layer_idx in RangeHelper.GetRange(LengthHelper.GetLength(seek_outputs[0][key])))
                        {
                            for (int i = 0; i < sub_keys.Length; i++)
                            {
                                var sub_key = sub_keys[i];
                                var sub_cache = sub_caches[i];

                                var stack = torch.stack(seek_outputs.Select(sub_output => (sub_output[key] as object).getattr<object>(sub_cache).getattr<object>(sub_key) as torch.Tensor))
                                    .squeeze(1).to(device);

                                var self_attention_k = stack[0];
                                var self_attention_v = stack[1];
                                var cross_attention_k = stack[2];
                                var cross_attention_v = stack[3];

                                all_past_key_values.Add([self_attention_k, self_attention_v, cross_attention_k, cross_attention_v]);
                            }
                        }

                        outputs[key] = new EncoderDecoderCache(new List<dynamic>() { all_past_key_values });
                    }
                    else
                    {
                        outputs[key] = null;
                    }
                }
            }

            var token_timestamps = outputs.get<Dictionary<string, dynamic>>("token_timestamps");

            if (token_timestamps is not null)
            {
                model_output_type = typeof(Dictionary<string, dynamic>);
            }

            return (new Dictionary<string, dynamic>()).update(outputs); ////to do
        }

        private (List<Dictionary<string, torch.Tensor>>, torch.Tensor) _retrieve_segment(torch.Tensor seek_sequence, dynamic seek_outputs, torch.Tensor time_offset, long? timestamp_begin,
                                                    torch.Tensor seek_num_frames, float time_precision, float time_precision_features, long input_stride,
                                                    int prev_idx, int idx, bool? return_token_timestamps, torch.Tensor decoder_input_ids)
        {
            // find the predicted "end of segment" predictions of Whisper
            // "end of segment" predictions occur whenever Whisper predicts a timestamp token
            torch.Tensor timestamp_tokens = seek_sequence.ge(timestamp_begin);
            var single_timestamp_ending = TorchHelper.GetBooleanArray(timestamp_tokens[^2..].tolist()).SequenceEqual([false, true]);
            var timestamp_segment_indices = torch.where(timestamp_tokens[..^1] & timestamp_tokens[1..])[0];
            timestamp_segment_indices.add_(1);
            var token_timestamps = return_token_timestamps == true ? seek_outputs[idx]["token_timestamps"] : new List<dynamic>();
            var idx_offset = decoder_input_ids.shape.LastOrDefault();
            var device = seek_sequence.device;
            var dtype = device.type == DeviceType.MPS ? torch.float32 : torch.float64;
            List<Dictionary<string, torch.Tensor>> segments = null;
            torch.Tensor segment_offset = null;

            // If whisper predicted a "end of segment" via a timestep token, let's go ever each
            // "end of segment" prediction and slice the decoding into segments accordingly
            if (timestamp_segment_indices.shape[0] > 0)
            {
                // if the output contains two consecutive timestamp tokens
                var slices = TorchHelper.GetInt32Array(timestamp_segment_indices.tolist()).ToList();
                segments = new List<Dictionary<string, torch.Tensor>>();

                if (single_timestamp_ending)
                {
                    slices.Add(LengthHelper.GetLength(seek_sequence));
                }
                else
                {
                    // we want to include the last timestamp token in the last segment to know it was no single ending
                    slices[slices.Count - 1] += 1;
                }

                var last_slice = 0;

                // Add each segment to list of all segments
                var i = 0;

                foreach (var current_slice in slices)
                {
                    var is_last_slice = i == slices.Count - 1;
                    var sliced_tokens = seek_sequence[last_slice..current_slice];
                    var start_timestamp_pos = sliced_tokens[0] - timestamp_begin;
                    var idx_sliced_tokens = !is_last_slice || single_timestamp_ending ? -1 : -2;
                    var end_timestamp_pos = sliced_tokens[idx_sliced_tokens] - timestamp_begin;


                    var start = time_offset[prev_idx] + start_timestamp_pos.to(dtype) * time_precision;
                    var end = time_offset[prev_idx] + end_timestamp_pos.to(dtype) * time_precision;
                    var idxs = (idx_offset + last_slice, idx_offset + current_slice);

                    segments.Add(new Dictionary<string, torch.Tensor>()
                    {
                        { "start", start },
                        { "end", end },
                        { "tokens", sliced_tokens },
                        { "idxs", idxs },
                        { "result", seek_outputs[idx] }
                    });

                    if (return_token_timestamps == true)
                    {
                        segments[segments.Count - 1]["token_timestamps"] = token_timestamps[((int)idx_offset + last_slice)..((int)idx_offset + current_slice)] + time_offset[prev_idx];
                    }

                    last_slice = current_slice;

                    i++;
                }

                if (single_timestamp_ending)
                {
                    // single timestamp at the end means no speech after the last timestamp.
                    segment_offset = seek_num_frames[prev_idx];
                }
                else
                {
                    // otherwise, ignore the unfinished segment and seek to the last timestamp
                    // here we throw away all predictions after the last predicted "end of segment"
                    // since we are cutting right in the middle of an audio
                    var last_timestamp_pos = seek_sequence[last_slice - 2].item<long>() - timestamp_begin;

                    segment_offset = last_timestamp_pos * input_stride;
                }
            }
            else
            {
                // If whisper does not predict any "end of segment" token, then
                // the whole decoding is considered a segment and we add it to the list of segments
                var timestamps = seek_sequence[timestamp_tokens.nonzero().flatten()];
                var last_timestamp_pos = (int)(seek_num_frames[prev_idx] * time_precision_features / time_precision);

                if (timestamps.numel() > 0 && (timestamps[-1] != timestamp_begin).item<bool>())
                {
                    // no consecutive timestamps but it has a timestamp; use the last one.
                    last_timestamp_pos = (timestamps[-1] - timestamp_begin).to(dtype).item<int>();
                }

                segments = new List<Dictionary<string, torch.Tensor>>()
                {
                    new Dictionary<string, torch.Tensor>()
                    {
                        {"start", time_offset[prev_idx] },
                        {"end", time_offset[prev_idx] + last_timestamp_pos * time_precision },
                        {"tokens", seek_sequence },
                        {"idxs", (idx_offset, idx_offset + seek_sequence.shape[0]) },
                        {"result", seek_outputs[idx] }
                    }
                };

                if (return_token_timestamps == true)
                {
                    segments[segments.Count - 1]["token_timestamps"] = token_timestamps[(int)idx_offset..(int)(idx_offset + seek_sequence.shape[0])] + time_offset[prev_idx];
                }

                segment_offset = seek_num_frames[prev_idx];
            }

            return (segments, segment_offset);
        }

        public (List<torch.Tensor>, List<Dictionary<string, dynamic>>, List<bool>, bool?[], System.Type) generate_with_fallback(GenerativePreTrainedModel gmodel, torch.Tensor segment_input, torch.Tensor decoder_input_ids, long cur_bsz,
                                            torch.Tensor seek, List<int> batch_idx_map, dynamic temperatures, GenerationConfig generation_config,
                                            LogitsProcessorList logits_processor, StoppingCriteriaList stopping_criteria,
                                            Func<int, torch.Tensor, List<int>> prefix_allowed_tokens_fn,
                                            bool? synced_gpus, bool? return_token_timestamps, bool?[] do_condition_on_prev_tokens,
                                            bool is_shortform, long batch_size, torch.Tensor attention_mask,
                                            Dictionary<string, dynamic> kwargs = null)
        {
            Dictionary<string, dynamic> dict = new Dictionary<string, dynamic>();

            foreach(var arg in kwargs)
            {
                if(arg.Value is torch.Tensor or NDArray or IEnumerable<torch.Tensor> or IEnumerable<NDArray>)
                {
                    dict.Add(arg.Key, arg.Value);
                }
                else
                {
                    try
                    {
                        dict.Add(arg.Key, ObjectHelper.Clone(arg.Value));
                    }
                    catch (Exception ex)
                    {
                        dict.Add(arg.Key, arg.Value);
                    }
                }
            }

            kwargs = dict;

            // 6.6 Batch generate current chunk
            var seek_sequence_list = Enumerable.Repeat<torch.Tensor>(null, (int)cur_bsz).ToList();
            var seek_outputs_list = Enumerable.Repeat<torch.Tensor>(null, (int)cur_bsz).ToList();
            var needs_fallback = Enumerable.Repeat(false, (int)cur_bsz).ToList();
            var should_skip = Enumerable.Repeat(false, (int)cur_bsz).ToList();
            var fallback_index_map = RangeHelper.GetRange((int)cur_bsz).ToList();

            if (generation_config.no_speech_threshold is not null)
            {
                this._setup_no_speech_detection(logits_processor, segment_input, decoder_input_ids, kwargs);
            }

            int fallback_idx = 0;

            dynamic seek_sequences = null;
            dynamic seek_outputs = null;
            System.Type model_output_type = null;

            foreach (var temperature in temperatures)
            {
                generation_config.do_sample = temperature is not null && temperature > 0.0f;
                generation_config.temperature = generation_config.do_sample == true ? temperature : 1.0f;

                if (generation_config.do_sample == true)
                {
                    generation_config.num_beams = 1;
                }

                Dictionary<string, dynamic> dict_generate_kwargs = new Dictionary<string, dynamic>();
             
                foreach (var arg in kwargs)
                {
                    if (arg.Value is torch.Tensor or NDArray or IEnumerable<torch.Tensor> or IEnumerable<NDArray>)
                    {
                        dict_generate_kwargs.Add(arg.Key, arg.Value);
                    }
                    else
                    {
                        try
                        {
                            dict_generate_kwargs.Add(arg.Key, ObjectHelper.Clone(arg.Value));
                        }
                        catch (Exception ex)
                        {
                            dict_generate_kwargs.Add(arg.Key, arg.Value);
                        }
                    }
                }

                var generate_kwargs = dict_generate_kwargs;

                foreach (var key in ArrayHelper.GetArray("do_sample", "temperature", "num_beams"))
                {
                    if (generate_kwargs.ContainsKey(key))
                    {
                        generate_kwargs.Remove(key);
                    }
                }

                cur_bsz = decoder_input_ids.shape[0];

                if (generation_config.cache_implementation == "static" && cur_bsz < batch_size)
                {
                    segment_input = nn.functional.pad(segment_input, [0, 0, 0, 0, 0, batch_size - cur_bsz], value: 0);
                    decoder_input_ids = nn.functional.pad(decoder_input_ids, [0, 0, 0, batch_size - cur_bsz], value: generation_config.pad_token_id.Value);

                    if (generate_kwargs.get<torch.Tensor>("decoder_attention_mask") is not null)
                    {
                        generate_kwargs["decoder_attention_mask"] = nn.functional.pad(generate_kwargs["decoder_attention_mask"] as torch.Tensor, [0, 0, 0, batch_size - cur_bsz], value: 1);
                    }

                    if (generate_kwargs.get<torch.Tensor>("encoder_outputs") is not null)
                    {
                        generate_kwargs["encoder_outputs"] = nn.functional.pad(generate_kwargs["encoder_outputs"] as torch.Tensor, [0, 0, 0, 0, 0, batch_size - cur_bsz], value: 0);
                    }
                }

                kwargs["decoder_input_ids"] = decoder_input_ids;
                kwargs["attention_mask"] = attention_mask;
                kwargs["suppress_tokens"] = generation_config.suppress_tokens;
                kwargs["begin_suppress_tokens"] = generation_config.begin_suppress_tokens;

                gmodel.config = this.config; ////????

                var args = new Dictionary<string, dynamic>()
                {
                    {"attention_mask", attention_mask },
                    {"decoder_input_ids", decoder_input_ids },
                    {"suppress_tokens", generation_config.suppress_tokens},
                    {"begin_suppress_tokens", generation_config.begin_suppress_tokens }
                };

                args.update(generate_kwargs);

                seek_outputs = base.generate(gmodel,
                                        segment_input,
                                        generation_config: generation_config,
                                        logits_processor: logits_processor,
                                        stopping_criteria: stopping_criteria,
                                        prefix_allowed_tokens_fn: prefix_allowed_tokens_fn,
                                        synced_gpus: synced_gpus,
                                        // See PR #48108 for more details. This is a hacky workaround to deal with the problem from legacy model
                                        // generation config.
                                        // Preserve suppress_tokens/begin_suppress_tokens that were cleared by
                                        // _retrieve_logit_processors(). Without this, _prepare_generation_config
                                        // inside super().generate() restores them from the model generation config
                                        // (defaults_only:True treats None as not set), causing duplicate/extra
                                        // logits processors in the assistant model during speculative decoding.
                                        kwargs: args
                                    );

                model_output_type = seek_outputs.GetType();

                // post-process sequence tokens and outputs to be in list form
                var post_result = this._postprocess_outputs(
                                                   seek_outputs: seek_outputs,
                                                   decoder_input_ids: decoder_input_ids,
                                                   return_token_timestamps: return_token_timestamps,
                                                   generation_config: generation_config,
                                                   is_shortform: is_shortform,
                                                   seek: seek,
                                                   batch_idx_map: batch_idx_map
                                               );

                seek_sequences = post_result.Item1;
                seek_outputs = post_result.Item2;

                if (cur_bsz < batch_size)
                {
                    seek_sequences = seek_sequences[..(int)cur_bsz];
                    seek_outputs = seek_outputs[..(int)cur_bsz];
                }

                // 6.7 Extract cut sequences from every sequence and check if fallback should be applied
                // Loop over each decoded audio individually as each decoding can be of a different length
                var new_fallback_index_map = new List<int>();
                var new_segment_input = new List<torch.Tensor>();
                var new_decoder_input_ids = new List<torch.Tensor>();
                var new_decoder_attention_mask = new List<torch.Tensor>();

                for (var i = 0; i < seek_sequences.shape[0]; i++)
                {
                    var seek_sequence = seek_sequences[i];

                    // remove all padding tokens, except for the eos token
                    if (seek_sequence[-1] == generation_config.pad_token_id)
                    {
                        var num_paddings = (seek_sequence == generation_config.pad_token_id).sum();

                        if (generation_config.pad_token_id == generation_config.eos_token_id)
                        {
                            // we do not remove the eos token id since it is needed for avg logprob calculation in _need_fallback
                            num_paddings -= 1;
                        }

                        if (num_paddings != 0)
                        {
                            seek_sequence = seek_sequence[..^num_paddings];
                        }
                    }

                    // check which sequences in batch need fallback & which should be skipped
                    var result = this._need_fallback(
                                                                    seek_sequence,
                                                                    seek_outputs,
                                                                    i,
                                                                    logits_processor,
                                                                    generation_config,
                                                                    this.config.vocab_size,
                                                                    temperature
                                                                );

                    needs_fallback[i] = result.Item1;
                    should_skip[i] = result.Item2;

                    // remove eos token
                    if (seek_sequence[-1] == generation_config.eos_token_id)
                    {
                        seek_sequence = seek_sequence[..^1];
                    }

                    seek_sequence_list[fallback_index_map[i]] = seek_sequence;
                    seek_outputs_list[fallback_index_map[i]] = seek_outputs[i];
                    var is_low_temperature = temperature is null || temperature < 0.5;

                    do_condition_on_prev_tokens[fallback_index_map[i]] = generation_config.condition_on_prev_tokens == true && is_low_temperature;

                    if (needs_fallback[i])
                    {
                        new_fallback_index_map.Add(fallback_index_map[i]);
                        new_segment_input.Add(segment_input[i]);
                        new_decoder_input_ids.Add(decoder_input_ids[i]);

                        if (kwargs.ContainsKey("decoder_attention_mask"))
                        {
                            new_decoder_attention_mask.Add(kwargs["decoder_attention_mask"][i]);
                        }
                    }
                }

                fallback_index_map = new_fallback_index_map;

                // if no sequence needs to be run with temperature fallback, we're finished
                if (fallback_index_map.Count == 0 || fallback_idx == temperatures.Count - 1)
                {
                    seek_sequences = seek_sequence_list;
                    seek_outputs = seek_outputs_list;
                    break;
                }

                // if we're still in the loop, make sure that decoder_input_ids and segment inputs are tensors
                decoder_input_ids = torch.stack(new_decoder_input_ids.ToArray());
                segment_input = torch.stack(new_segment_input.ToArray());

                if (kwargs.ContainsKey("decoder_attention_mask"))
                {
                    kwargs["decoder_attention_mask"] = torch.stack(new_decoder_attention_mask);
                }

                fallback_idx++;
            }

            return (seek_sequences, seek_outputs, should_skip, do_condition_on_prev_tokens, model_output_type);
        }

        private (bool, bool) _need_fallback(dynamic seek_sequence,
                                                  dynamic seek_outputs,
                                                  int index,
                                                  LogitsProcessorList logits_processor,
                                                  GenerationConfig generation_config,
                                                  long? vocab_size,
                                                  dynamic temperature)
        {
            var needs_fallback = false;
            var should_skip = false;

            if (generation_config.compression_ratio_threshold is not null)
            {
                var compression_ratio = this._retrieve_compression_ratio(seek_sequence, vocab_size);

                if (compression_ratio > generation_config.compression_ratio_threshold)
                {
                    needs_fallback = true;
                }
            }

            dynamic logprobs = null;

            if (generation_config.logprob_threshold is not null)
            {
                if (seek_outputs[0].hasattr("sequences_scores"))
                {
                    logprobs = (seek_outputs as List<dynamic>).Select(s => s["sequences_scores"]).ToList()[index];
                }
                else
                {
                    var scores = seek_outputs[index]["scores"];
                    logprobs = this._retrieve_avg_logprobs(
                                       scores,
                                       seek_sequence,
                                       temperature
                                   );
                }

                if (logprobs < generation_config.logprob_threshold)
                {
                    needs_fallback = true;
                }
            }

            if (generation_config.no_speech_threshold is not null)
            {
                var no_speech_prob = _get_attr_from_logit_processors(logits_processor, typeof(WhisperNoSpeechDetection), "no_speech_prob");

                if (logprobs < generation_config.logprob_threshold
                    && no_speech_prob[index] > generation_config.no_speech_threshold)
                {
                    needs_fallback = false;
                    should_skip = true;
                }
            }

            return (needs_fallback, should_skip);
        }

        private float _retrieve_avg_logprobs(torch.Tensor scores, torch.Tensor tokens, dynamic temperature)
        {
            var rescale_temperature = temperature > 0.0 ? temperature : 1;
            scores = torch.stack([scores]).to(tokens.device);

            if (scores.shape[0] > tokens.shape[0])
            {
                scores = scores[..(int)tokens.shape[0]];
            }
            else
            {
                tokens = tokens[^(int)scores.shape[0]..];
            }

            torch.Tensor logprobs = nn.functional.log_softmax((scores * rescale_temperature).@float(), dim: -1).to(scores.dtype);

            // retrieve logprob of selected tokens and sum
            // don't remove the eos token logprob! it counts in avg_logprob calculation in the original implementation
            var sum_logprobs = RangeHelper.GetRange((int)logprobs.shape[0]).Select(i => logprobs[i][tokens[i]].item<float>()).Sum();

            var avg_logprobs = sum_logprobs / tokens.shape[0];

            return avg_logprobs;
        }

        /// <summary>
        /// Compute byte length of zlib compressed token bytes vs. byte length of raw token bytes
        /// </summary>
        /// <param name="tokens"></param>
        /// <param name="vocab_size"></param>
        /// <returns></returns>
        private dynamic _retrieve_compression_ratio(dynamic tokens, long? vocab_size)
        {
            var length = (int)(Math.Log2(vocab_size.Value) / 8) + 1;
            //var token_bytes = b"".join([t.to_bytes(length, "little") for t in tokens.tolist()]) ;
            //var compression_ratio = len(token_bytes) / len(zlib.compress(token_bytes));

            return 1; // compression_ratio; ////to do
        }

        private (torch.Tensor, dynamic) _postprocess_outputs(dynamic seek_outputs, torch.Tensor decoder_input_ids, bool? return_token_timestamps,
                                   GenerationConfig generation_config, bool is_shortform, torch.Tensor seek, List<int> batch_idx_map)
        {
            // remove all previously passed decoder input ids
            // should happen only if it is the first generated segment
            var start_idx = decoder_input_ids.shape.LastOrDefault();

            if (seek_outputs is torch.Tensor tensor)
            {
                return (tensor[TensorIndex.Colon, (int)start_idx..], tensor);
            }

            if (return_token_timestamps == true && generation_config.alignment_heads.HasValue())
            {
                dynamic num_frames = generation_config.num_frames;

                if (num_frames is not null)
                {
                    num_frames = num_frames - seek;
                    num_frames = num_frames[batch_idx_map];
                }

                seek_outputs["token_timestamps"] = this._extract_token_timestamps(
                    seek_outputs,
                    generation_config.alignment_heads,
                    num_frames: num_frames,
                    num_input_ids: decoder_input_ids.shape.LastOrDefault()
                );
            }

            Func<dynamic, string, long, bool, torch.Tensor, dynamic> split_by_batch_index = (values, key, batch_idx, is_shortform, beam_indices) =>
            {
                IEnumerable<Tensor> SplitBatch(Tensor t) => Enumerable.Range(0, (int)t.shape[0]).Select(i => t[i]);

                if (beam_indices is not null && key == "scores")
                {
                    return SplitBatch(values).Zip(SplitBatch(beam_indices[batch_idx][..(int)values.shape[0]]), (v, beam_idx) => v[beam_idx].cpu()).ToList();
                }

                if (ArrayHelper.GetArray("scores", "encoder_attentions", "encoder_hidden_states", "logits").Contains(key))
                {
                    return SplitBatch(values).Select(v => v[(int)batch_idx].cpu()).ToList();
                }

                if (ArrayHelper.GetArray("decoder_attentions", "decoder_hidden_states", "cross_attentions").Contains(key))
                {
                    return SplitBatch(values).Select(v => SplitBatch(v).Select(w => w[batch_idx][TensorIndex.None].cpu()));
                }
                else if (key == "past_key_values")
                {
                    if (!is_shortform)
                    {
                        // we don't save `past_key_values` as this is too costly for longform
                        return null;
                    }

                    var all_past_key_values = new List<dynamic>();

                    foreach (var layer_idx in RangeHelper.GetRange(this.config.decoder_layers))
                    {
                        var layer_cache = (
                               values.self_attention_cache.layers[layer_idx].keys[batch_idx][TensorIndex.None].cpu(),
                               values.self_attention_cache.layers[layer_idx].values[batch_idx][TensorIndex.None].cpu(),
                               values.cross_attention_cache.layers[layer_idx].keys[batch_idx][TensorIndex.None].cpu(),
                               values.cross_attention_cache.layers[layer_idx].values[batch_idx][TensorIndex.None].cpu()
                           );

                        all_past_key_values.Add(layer_cache);
                    }

                    return new EncoderDecoderCache(all_past_key_values);
                }

                return values[batch_idx].cpu();
            };

            var sequence_tokens = seek_outputs["sequences"][TensorIndex.Colon, (int)start_idx..];
            var seek_outputs_result = new List<dynamic>();

            foreach (var i in RangeHelper.GetRange(sequence_tokens.shape[0]))
            {
                seek_outputs_result.Add((seek_outputs as Dictionary<string, dynamic>).ToDictionary(item => item.Key,
                    item => split_by_batch_index(item.Value, item.Key, i, is_shortform, seek_outputs.get<List<List<int>>>("beam_indices"))));
            }

            return (sequence_tokens, seek_outputs_result);
        }

        /// <summary>
        /// Calculates token-level timestamps using the encoder-decoder cross-attentions and dynamic time-warping (DTW) to
        /// map each output token to a position in the input audio. If `num_frames` is specified, the encoder-decoder
        /// cross-attentions will be cropped before applying DTW.
        /// </summary>
        /// <param name="generate_outputs"></param>
        /// <param name="alignment_heads"></param>
        /// <param name="time_precision"></param>
        /// <param name="num_frames"></param>
        /// <param name="num_input_ids"></param>
        /// <returns></returns>
        private dynamic _extract_token_timestamps(dynamic generate_outputs, List<List<int>> alignment_heads, float time_precision = 0.02f,
                                                  dynamic num_frames = null, long? num_input_ids = null)
        {
            // Create a list with `decoder_layers` elements, each a tensor of shape
            // (batch size * num beams, attention_heads, output length, input length).
            var cross_attentions = new List<torch.Tensor>();

            foreach (var i in RangeHelper.GetRange(this.config.decoder_layers))
            {
                var array = (generate_outputs.cross_attentions as List<dynamic>).Select(x => x[i] as torch.Tensor).ToArray(); ////to do
                cross_attentions.Add(torch.cat(array, dim: 2));
            }

            // Select specific cross-attention layers and heads. This is a tensor
            // of shape (batch size * num beams, num selected heads, output length, input length).
            var header_array = alignment_heads.Select(item => cross_attentions[item[0]][TensorIndex.Colon, item[1]]).ToArray();
            var weights = torch.stack(header_array);
            weights = weights.permute([1, 0, 2, 3]);

            dynamic weight_length = null;

            if (generate_outputs.ContainsKey("beam_indices"))
            {
                // If beam search was used, the sequence length of the outputs may not be the real sequence length:
                // beam search may end up returning a sequence that finished a few steps earlier while decoding.
                // In that case, the `cross_attentions` weights are too long and we have to make sure that they have
                // the right `output_length`

                // get the real sequence length of the longest sequence, crop the beam_indices to the real length
                weight_length = (generate_outputs.beam_indices != -1).sum(-1).max();
                var beam_indices = generate_outputs.beam_indices[TensorIndex.Colon, ..weight_length];

                torch.Tensor unrolled_beam_indices = null;

                // The first forward pass (prefill) may have processed more than one token and, therefore, contain
                // cross-attention weights for several tokens.
                // Let's unroll the first `beam_indices` accordingly, so we can use it to gather the weights.
                if (num_input_ids is not null && (num_input_ids > 1))
                {
                    // `-1`: `beam_indices` can be used as-is to gather the weights when `num_input_ids` is 1
                    weight_length += num_input_ids - 1;
                    var beam_indices_first_step_unrolled = torch.ones(beam_indices.shape[0], num_input_ids.Value - 1, device: beam_indices.device, dtype: torch.@long) * (beam_indices[TensorIndex.Colon, 0..1]);

                    unrolled_beam_indices = torch.cat([beam_indices_first_step_unrolled, beam_indices], dim: -1);
                }
                else
                {
                    unrolled_beam_indices = beam_indices;
                }

                // If beam index is still -1, it means that the associated token id is EOS
                // We need to replace the index with 0 since index_select gives an error if any of the indexes is -1.
                unrolled_beam_indices = unrolled_beam_indices.masked_fill(unrolled_beam_indices == -1, 0);

                // Select the cross attention from the right beam for each output sequence, up to the real sequence
                // length (`weight_length`)
                weights = torch.stack(RangeHelper.GetRange((int)unrolled_beam_indices.shape[1]).Select(i => torch.index_select(weights[TensorIndex.Colon, TensorIndex.Colon, i, TensorIndex.Colon], dim: 0, index: unrolled_beam_indices[TensorIndex.Colon, i])).ToArray()
                          , dim: 2);
            }

            // make sure timestamps are as long as weights
            long input_length = weight_length ?? cross_attentions[0].shape[2];
            long batch_size = generate_outputs.sequences.shape[0];

            var timestamps = torch.zeros(new long[] { batch_size, input_length + 1 }, dtype: torch.float32, device: generate_outputs.sequences.device);

            if (num_frames is not null)
            {
                // two cases:
                // 1. num_frames is the same for each sample -> compute the DTW matrix for each sample in parallel
                // 2. num_frames is different, compute the DTW matrix for each sample sequentially

                // we're using np.unique because num_frames can be int/list/tuple
                if (num_frames is int or long or float)
                {
                    weights = weights[TensorIndex.Ellipsis, ..(int)Math.Floor(num_frames.Value / 2.0f)];
                }
                else if (ObjectHelper.IsListOrTuple(num_frames) || num_frames is NDArray && LengthHelper.GetLength(np.unique(num_frames)) == 1)
                {
                    weights = weights[TensorIndex.Ellipsis, ..(int)Math.Floor(num_frames[0] / 2.0f)];
                }
                else if (num_frames is torch.Tensor && LengthHelper.GetLength(np.unique(num_frames)) == 1)
                {
                    weights = weights[TensorIndex.Ellipsis, ..(int)Math.Floor(num_frames[0] / 2.0f)];
                }
                else
                {
                    // num_frames is of shape (batch_size,) whereas batch_size is truly batch_size*num_return_sequences
                    var repeat_time = num_frames is int or long or float ? batch_size : Math.Floor(batch_size * 1.0 / LengthHelper.GetLength(num_frames));
                    num_frames = num_frames is torch.Tensor ? num_frames.cpu() : num_frames;
                    num_frames = np.repeat(num_frames, repeat_time);
                }
            }

            // let's ignore decoder_input_ids that can negatively impact the DTW while we know they have timestamps 0.0s
            // (they are not taken into account for the DTW in OAI implementation)
            if (num_input_ids is not null)
            {
                weights = weights[TensorIndex.Colon, TensorIndex.Colon, (int)num_input_ids.Value.., TensorIndex.Colon];
            }

            // Since we ignore `decoder_input_ids` in the DTW and in the case where we generated only one token (for which we don't have cross attentions, see below comments),
            // the DTW sequence length is 0 and we should return only 0.0s for the token timestamps
            if (weights.shape[2] == 0)
            {
                return timestamps;
            }

            if (num_frames is null || num_frames is int or long or float)
            {
                // Normalize and smoothen the weights.
                var std = torch.std(weights, dimensions: -2, keepdim: true, unbiased: false);
                var mean = torch.mean(weights, dimensions: [-2], keepdim: true);
                weights = (weights - mean) / std;
                weights = _median_filter(weights, this.config.median_filter_width);

                // Average the different cross-attention heads.
                weights = weights.mean(dimensions: [1]);
            }

            // Perform dynamic time warping on each element of the batch.
            foreach (var batch_idx in RangeHelper.GetRange((int)batch_size))
            {
                torch.Tensor matrix = null;

                if (num_frames is not null && (ObjectHelper.IsListOrTuple(num_frames) || num_frames is NDArray or torch.Tensor))
                {
                    matrix = weights[batch_idx, TensorIndex.Ellipsis, ..(int)Math.Floor(num_frames[batch_idx] / 2.0)];

                    // Normalize and smoothen the weights.
                    var std = torch.std(matrix, dimensions: [-2], keepdim: true, unbiased: false);
                    var mean = torch.mean(matrix, dimensions: [-2], keepdim: true);
                    matrix = (matrix - mean) / std;
                    matrix = _median_filter(matrix, this.config.median_filter_width);

                    // Average the different cross-attention heads.
                    matrix = matrix.mean(dimensions: [1]);
                }
                else
                {
                    matrix = weights[batch_idx];
                }

                var (text_indices, time_indices) = _dynamic_time_warping(TorchHelper.Get2DimensonArray<double>(-matrix.cpu().@double()));
                var jumps = np.pad(np.diff(text_indices), (1, 0), constant_values: 1).astype(typeof(bool));
                var jump_times = time_indices[jumps] * time_precision;

                // each predicted token has a corresponding timestamp, expect the eos token (or last predicted token) for which we don't retrieve cross attentions
                // (indeed contrary to OAI that re-run a full forward to retrieve cross attentions for each token and therefore also the last one predicted, we retrieve
                // cross attentions directly from the auto-regressive generation, so we don't have cross attentiosn for the token at the end of the sequence. Nevertheless,
                // that is not important since we expect this last token to be the eos token)
                // 1. for decoder_input_ids, we set the timestamps to 0.0
                // 2. for the eos token (or last predicted token), we simply duplicate the timestamp of the last non-eos token
                timestamps[batch_idx] = torch.cat([torch.zeros([num_input_ids.Value]), torch.tensor(TorchHelper.GetFloatArray(jump_times.tolist())), torch.tensor([jump_times[-1].item<float>()])]);
            }

            return timestamps;
        }

        /// <summary>
        /// Measures similarity between two temporal sequences: the input audio and the output tokens. Used to generate
        /// token-level timestamps.
        /// </summary>
        /// <param name="matrix"></param>
        private (NDArray, NDArray) _dynamic_time_warping(NDArray matrix)
        {
            var (output_length, input_length) = (matrix.shape[0], matrix.shape[1]);
            var cost = np.ones((output_length + 1, input_length + 1), dtype: np.float32) * np.inf;
            var trace = -np.ones((output_length + 1, input_length + 1), dtype: np.float32);

            cost[0, 0] = 0;

            foreach (var j in RangeHelper.GetRange(1, (int)input_length + 1))
            {
                foreach (var i in RangeHelper.GetRange(1, (int)output_length + 1))
                {
                    var c0 = cost[i - 1, j - 1];
                    var c1 = cost[i - 1, j];
                    var c2 = cost[i, j - 1];
                    NDArray c, t;

                    if ((c0 < c1).item<bool>() && (c0 < c2).item<bool>())
                    {
                        (c, t) = (c0, 0);
                    }

                    else if ((c1 < c0).item<bool>() && (c1 < c2).item<bool>())
                    {
                        (c, t) = (c1, 1);
                    }

                    else
                    {
                        (c, t) = (c2, 2);
                    }

                    cost[i, j] = matrix[i - 1, j - 1] + c;
                    trace[i, j] = t;
                }
            }

            // backtrace
            var ii = trace.shape[0] - 1;
            var jj = trace.shape[1] - 1;
            trace[0, ":"] = 2;
            trace[":", 0] = 1;

            dynamic text_indices = new List<long>();
            dynamic time_indices = new List<long>();

            while (ii > 0 || jj > 0)
            {
                text_indices.Add(ii - 1);
                time_indices.Add(jj - 1);

                if (trace[ii, jj].item<float>() == 0)
                {
                    ii -= 1;
                    jj -= 1;
                }
                else if (trace[ii, jj].item<float>() == 1)
                {
                    ii -= 1;
                }
                else if (trace[ii, jj].item<float>() == 2)
                {
                    jj -= 1;
                }
                else
                {
                    throw new RuntimeError($"Internal error in dynamic time warping. Unexpected trace[{ii}, {jj}]. Please file a bug report.");
                }
            }

            text_indices = np.array(text_indices.ToArray())["::- 1"];
            time_indices = np.array(time_indices.ToArray())["::- 1"];

            return (text_indices, time_indices);
        }

        /// <summary>
        /// Applies a median filter of width `filter_width` along the last dimension of the input.
        /// </summary>
        /// <param name="inputs"></param>
        /// <param name="filter_width"></param>
        /// <returns></returns>
        private torch.Tensor _median_filter(torch.Tensor inputs, int filter_width)
        {
            if (filter_width <= 0 || filter_width % 2 != 1)
            {
                throw new ValueError("`filter_width` should be an odd number");
            }

            var pad_width = (long)Math.Floor(filter_width / 2.0f);

            if (inputs.shape.LastOrDefault() <= pad_width)
            {
                return inputs;
            }

            // Pad the left and right edges.
            inputs = nn.functional.pad(inputs, [pad_width, pad_width, 0, 0], mode: PaddingModes.Reflect);

            // sort() is faster than torch.median (https://github.com/pytorch/pytorch/issues/51450)
            var result = inputs.unfold(-1, filter_width, 1).sort().Item1[TensorIndex.Ellipsis, pad_width];

            return result;
        }

        private void _setup_no_speech_detection(LogitsProcessorList logits_processor, torch.Tensor segment_input, torch.Tensor decoder_input_ids, Dictionary<string, dynamic> kwargs)
        {
            var processor = logits_processor.FirstOrDefault(cls => cls.GetType() == typeof(WhisperNoSpeechDetection));

            if (processor == null)
            {
                return;
            }

            var extra_kwargs = kwargs.Where(item => item.Value is torch.Tensor).ToDictionary(item => item.Key, item => item.Value);
            var dict = new Dictionary<string, dynamic>()
            {
                {"inputs", segment_input},
                {"input_ids", decoder_input_ids }
            };

            dict.update(extra_kwargs);

            processor.setattr("inputs", dict);
        }

        private void _set_max_new_tokens_and_length(WhisperConfig config, torch.Tensor decoder_input_ids, GenerationConfig generation_config)
        {
            long? max_new_tokens = generation_config.max_new_tokens is not null ? generation_config.max_new_tokens : 0;

            if (max_new_tokens + decoder_input_ids.shape.LastOrDefault() > this.config.max_target_positions)
            {
                throw new ValueError($"The length of `decoder_input_ids`, including special start tokens, prompt tokens, and previous tokens, is {decoder_input_ids.shape.LastOrDefault()}, " +
                                     $" and `max_new_tokens` is {max_new_tokens}. Thus, the combined length of " +
                                     $"`decoder_input_ids` and `max_new_tokens` is: {max_new_tokens + decoder_input_ids.shape.LastOrDefault()}. This exceeds the " +
                                     $"`max_target_positions` of the Whisper model: {this.config.max_target_positions}. " +
                                     "You should either reduce the length of your prompt, or reduce the value of `max_new_tokens`, " +
                                     $"so that their combined length is less than {this.config.max_target_positions}."
                                   );
            }

            var num_initial_tokens = Math.Min(Math.Floor(config.max_target_positions / 2.0) - 1, decoder_input_ids.shape.LastOrDefault());

            // Make sure we don't get larger than `max_length`
            if (generation_config.max_length is not null && generation_config.max_new_tokens is null)
            {
                var max_length = (long)Math.Min(generation_config.max_length.Value + num_initial_tokens, config.max_target_positions);

                LogHelper.LogInfo($"Increase max_length from {generation_config.max_length} to {max_length} since input is conditioned on previous segment.");

                generation_config.max_length = max_length;
            }
            else if (generation_config.max_new_tokens is not null
                && generation_config.max_new_tokens + decoder_input_ids.shape.LastOrDefault() > config.max_target_positions)
            {
                max_new_tokens = config.max_target_positions - decoder_input_ids.shape.LastOrDefault();

                generation_config.max_new_tokens = max_new_tokens;
            }
        }

        private (torch.Tensor, Dictionary<string, dynamic>) _prepare_decoder_input_ids(long cur_bsz,
                                                              torch.Tensor init_tokens,
                                                              List<List<Dictionary<string, dynamic>>> current_segments,
                                                              List<int> batch_idx_map,
                                                              bool?[] do_condition_on_prev_tokens,
                                                              torch.Tensor prompt_ids,
                                                              GenerationConfig generation_config,
                                                              WhisperConfig config,
                                                              Device device,
                                                              torch.Tensor suppress_tokens,
                                                              long? timestamp_begin,
                                                              Dictionary<string, dynamic> kwargs)
        {
            torch.Tensor decoder_input_ids = null;

            if (kwargs.ContainsKey("decoder_input_ids"))
            {
                decoder_input_ids = kwargs.pop("decoder_input_ids");

                return (decoder_input_ids, kwargs);
            }

            var cut_off_length = (int)Math.Floor(config.max_target_positions / 2.0f) - 1;

            decoder_input_ids = init_tokens[batch_idx_map.ToArray()];

            var prev_start_of_text = generation_config.getattr<int?>("prev_sot_token_id", null);

            if (prev_start_of_text is null)
            {
                if (suppress_tokens is not null && LengthHelper.GetLength(suppress_tokens) >= 2)
                {
                    prev_start_of_text = suppress_tokens[^2].item<int>();
                }
                 else
                {
                    prev_start_of_text = null;
                }
            }

            if (do_condition_on_prev_tokens.Any() && current_segments[0].Count > 0)
            {
                // according to https://github.com/openai/whisper/blob/e58f28804528831904c3b6f2c0e473f346223433/whisper/decoding.py#L609
                var active_segments = batch_idx_map.Select(i => do_condition_on_prev_tokens[i] == true ? current_segments[i] : null).ToList();
                torch.Tensor prev_ids = null;

                if (prompt_ids is not null && generation_config.prompt_condition_type == "all-segments")
                {
                    prev_ids = prompt_ids;
                }
                else
                {
                    var one_tensor = torch.ones([cur_bsz, 1], device: device, dtype: torch.@long);
                    prev_ids = prev_start_of_text is not null ? prev_start_of_text * one_tensor[0] : null;
                }

                var padding = generation_config.cache_implementation == "static" ? "max_length" : "longest";

                var (prev_tokens, _) = _pad_to_max_length(
                                    active_segments,
                                    generation_config.pad_token_id,
                                    device: device,
                                    padding_side: "left",
                                    padding: padding,
                                    bos_token_tensor: prev_ids,
                                    cut_off_length: cut_off_length,
                                    skip_ending_double_timestamps: true,
                                    timestamp_begin: timestamp_begin
                                );

                decoder_input_ids = torch.cat([prev_tokens, decoder_input_ids], dim: -1);

                kwargs["decoder_attention_mask"] = decoder_input_ids != generation_config.pad_token_id;
            }
            else if (prompt_ids is not null)
            {
                var prev_tokens = prompt_ids[TensorIndex.None].repeat(decoder_input_ids.shape[0], 1);
                decoder_input_ids = torch.cat([prev_tokens, decoder_input_ids], dim: -1);

                // make sure `"decoder_attention_mask"` is not passed to forward
                kwargs.pop("decoder_attention_mask", null);
            }
            else
            {
                // make sure `"decoder_attention_mask"` is not passed to forward
                kwargs.pop("decoder_attention_mask", null);
            }

            return (decoder_input_ids, kwargs);
        }

        /// <summary>
        /// skip_ending_double_timestamps: when the segment ended with two timestamp tokens, whether to ignore the last timestamp token
        /// see https://github.com/huggingface/transformers/pull/35750
        /// </summary>
        /// <param name="current_segments"></param>
        /// <param name="pad_token_id"></param>
        /// <param name="device"></param>
        /// <param name="padding_side"></param>
        /// <param name="padding"></param>
        /// <param name="bos_token_tensor"></param>
        /// <param name="cut_off_length"></param>
        /// <param name="return_token_timestamps"></param>
        /// <param name="force_unique_generate_call"></param>
        /// <param name="skip_ending_double_timestamps"></param>
        /// <param name="timestamp_begin"></param>
        /// <returns></returns>
        private (torch.Tensor, torch.Tensor) _pad_to_max_length(List<List<Dictionary<string, dynamic>>> current_segments,
                                            long? pad_token_id,
                                            Device device,
                                            string padding_side = "right",
                                            string padding = "longest",
                                            torch.Tensor bos_token_tensor = null,
                                            int? cut_off_length = null,
                                            bool return_token_timestamps = false,
                                            bool force_unique_generate_call = false,
                                            bool skip_ending_double_timestamps = false,
                                            long? timestamp_begin = null)
        {
            var max_total_length = 0l;
            var sequences = new List<torch.Tensor>();
            var token_timestamps_list = new List<torch.Tensor>();
            torch.Tensor sequences_tensor = null;

            if (!ArrayHelper.GetArray("right", "left").Contains(padding_side))
            {
                throw new ValueError($"`padding_side` must be either 'right' or 'left', not {padding_side}");
            }

            if (!ArrayHelper.GetArray("longest", "max_length").Contains(padding))
            {
                throw new ValueError($"`padding` must be either 'longest' or 'max_length', not {padding}");
            }
            else if (padding == "max_length" && cut_off_length is null)
            {
                throw new ValueError("`cut_off_length` must be specified when `padding='max_length'`");
            }

            if (force_unique_generate_call)
            {
                var sequences_list = new List<torch.Tensor>();
                var timestamps_list = new List<torch.Tensor>();

                foreach (var segments in current_segments)
                {
                    var result = segments[0]["result"];

                    sequences_list.Add(result is torch.Tensor ? result : result["sequences"]);

                    if (return_token_timestamps)
                    {
                        timestamps_list.Add(result["token_timestamps"]);
                    }
                }

                sequences_tensor = torch.stack(sequences_list.ToArray(), dim: 0);

                if (return_token_timestamps)
                {
                    var token_timestamps = torch.stack(timestamps_list.ToArray(), dim: 0);

                    return (sequences_tensor, token_timestamps);
                }

                return (sequences_tensor, null);
            }

            foreach (var current_segment_list in current_segments)
            {
                if (current_segment_list is not null && current_segment_list.Select(d => d["tokens"]).Count() > 0)
                {
                    var sequences_list = new List<torch.Tensor>();

                    foreach (var d in current_segment_list)
                    {
                        if (skip_ending_double_timestamps && d["tokens"].Count > 2 && d["tokens"].TaskLast(2).FirstOrDefault() >= timestamp_begin)
                        {
                            // the segment finishes with two timestamp tokens
                            // we need to ignore the last timestamp token
                            // see https://github.com/huggingface/transformers/pull/34537
                            sequences_list.Add(d["tokens"].SkipLast(1).ToList());
                        }
                        else
                        {
                            sequences_list.Add(d["tokens"]);
                        }
                    }

                    var sequence = torch.cat(sequences_list, dim: -1);
                    torch.Tensor token_timestamps = null;

                    if (return_token_timestamps)
                    {
                        token_timestamps = torch.cat(current_segment_list.Select(d => d["result"]["token_timestamps"][d["idxs"][0]..d["idxs"][1]] as torch.Tensor).ToArray(), dim: -1);
                    }

                    if (cut_off_length is not null)
                    {
                        sequence = sequence[^cut_off_length.Value..];

                        if (return_token_timestamps)
                        {
                            token_timestamps = token_timestamps[^cut_off_length.Value..];
                        }
                    }

                    if (bos_token_tensor is not null)
                    {
                        sequence = torch.cat([bos_token_tensor, sequence]);

                        if (return_token_timestamps)
                        {
                            token_timestamps = torch.cat([torch.ones_like(bos_token_tensor, device: device) * 0.0, token_timestamps]);
                        }
                    }

                    sequences.Add(sequence);

                    if (return_token_timestamps)
                    {
                        token_timestamps_list.Add(token_timestamps);
                    }

                    max_total_length = Math.Max(max_total_length, (int)sequences.LastOrDefault().shape[0]);
                }
                else if (bos_token_tensor is not null)
                {
                    sequences.Add(bos_token_tensor);

                    if (return_token_timestamps)
                    {
                        token_timestamps_list.Add(torch.ones_like(bos_token_tensor, device: device) * 0.0);
                    }
                }
                else
                {
                    sequences.Add(torch.tensor(new long[] { }, device: device));

                    if (return_token_timestamps)
                    {
                        token_timestamps_list.Add(torch.tensor(new long[] { }, device: device));
                    }
                }
            }

            max_total_length = padding == "max_length" ? cut_off_length.Value + 1 : max_total_length;

            foreach (var i in RangeHelper.GetRange(current_segments.Count))
            {
                var pad_length = max_total_length - sequences[i].shape[0];
                long[] pad = padding_side == "right" ? [0l, pad_length] : [pad_length, 0l];

                sequences[i] = nn.functional.pad(sequences[i], pad: pad, value: pad_token_id.Value);

                if (return_token_timestamps)
                {
                    token_timestamps_list[i] = nn.functional.pad(
                        token_timestamps_list[i],
                        pad: pad,
                        value: token_timestamps_list[i].shape[0] > 0 ? token_timestamps_list[i][-1].item<double>() : 0.0d
                    );
                }
            }

            sequences_tensor = torch.stack(sequences, dim: 0);

            if (return_token_timestamps)
            {
                var token_timestamps = torch.stack(token_timestamps_list, dim: 0);

                return (sequences_tensor, token_timestamps);
            }
            else
            {
                return (sequences_tensor, null);
            }
        }

        private torch.Tensor _get_attr_from_logit_processors(LogitsProcessorList logits_processor, System.Type logit_processor_class, string attribute_name)
        {
            if (logits_processor is not null)
            {
                var processor = logits_processor.FirstOrDefault(cls => cls.GetType() == logit_processor_class);

                if (processor is not null)
                {
                    return processor.getattr<torch.Tensor>(attribute_name, null);
                }
            }

            return null;
        }

        private torch.Tensor _get_input_segment(torch.Tensor input_features, torch.Tensor seek, torch.Tensor seek_num_frames, long? num_segment_frames,
                                           long cur_bsz, List<int> batch_idx_map)
        {
            if (input_features is null)
            {
                return null;
            }

            var segment_input = new List<torch.Tensor>();

            foreach (var i in RangeHelper.GetRange((int)cur_bsz))
            {
                var prev_i = batch_idx_map[i];    

                int start = seek[prev_i].shape.Length == 0 ? 0: seek[prev_i].ToScalar().ToInt32();
                int end = start + seek_num_frames[prev_i].ToScalar().ToInt32();               

                var segment_input_slice = input_features[i..(i + 1), TensorIndex.Colon, start..end];

                if (segment_input_slice.shape.LastOrDefault() < num_segment_frames)
                {
                    // pad to 3000 if necessary
                    segment_input_slice = nn.functional.pad(segment_input_slice, pad: [0, num_segment_frames.Value - segment_input_slice.shape.LastOrDefault()]);
                }

                segment_input.Add(segment_input_slice);
            }

            var result = torch.cat(segment_input, dim: 0);

            return result;
        }

        private (torch.Tensor, long, List<int>) _maybe_reduce_batch(torch.Tensor input_features, torch.Tensor seek, torch.Tensor max_frames,
                                                                    long cur_bsz, List<int> batch_idx_map)
        {
            var prev_bsz = cur_bsz;
            var new_batch_idx_map = new List<int>();

            foreach (var i in RangeHelper.GetRange((int)prev_bsz))
            {
                var prev_i = batch_idx_map[i];

                if ((seek[prev_i] >= max_frames[prev_i]).item<bool>())
                {
                    var cut_index = i + (cur_bsz - prev_bsz);
                    cur_bsz -= 1;

                    input_features = torch.cat([input_features[..(int)cut_index], input_features[(int)(cut_index + 1)..]], dim: 0);
                }
                else
                {
                    // cut out index that goes away
                    new_batch_idx_map.Add(prev_i);
                }
            }

            return (input_features, cur_bsz, new_batch_idx_map);
        }

        private List<List<Dictionary<string, dynamic>>> _prepare_segments(torch.Tensor prompt_ids, long batch_size, GenerationConfig generation_config)
        {
            List<List<Dictionary<string, dynamic>>> current_segments = null;

            if (prompt_ids is not null && generation_config.prompt_condition_type == "first-segment")
            {
                var prev_sot_token_id = generation_config.getattr<dynamic>("prev_sot_token_id", null);
                prompt_ids = prompt_ids[0] == prev_sot_token_id ? prompt_ids[1..] : prompt_ids;

                var item = new List<Dictionary<string, dynamic>>() { new Dictionary<string, dynamic>() { { "tokens", prompt_ids } } };
                current_segments = Enumerable.Repeat(item, (int)batch_size).ToList();
            }
            else
            {
                var item = new List<Dictionary<string, dynamic>>() { new Dictionary<string, dynamic>() { } };
                current_segments = Enumerable.Repeat(item, (int)batch_size).ToList();
            }

            return current_segments;
        }

        private (List<int>, long, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool?[])
            _expand_variables_for_generation(torch.Tensor input_features, torch.Tensor seek, torch.Tensor max_frames,
                                             torch.Tensor init_tokens, long batch_size, bool? condition_on_prev_tokens, GenerationConfig generation_config)
        {
            List<int> batch_idx_map = null;
            long cur_bsz = 0;
            bool?[] do_condition_on_prev_tokens = null;

            if (generation_config.num_return_sequences is not null && generation_config.num_return_sequences > 1)
            {
                batch_idx_map = RangeHelper.GetRange((int)batch_size * generation_config.num_return_sequences.Value).ToList();
                cur_bsz = batch_idx_map.Count;
                do_condition_on_prev_tokens = Enumerable.Repeat(condition_on_prev_tokens, batch_idx_map.Count).ToArray();

                input_features = input_features.repeat_interleave(generation_config.num_return_sequences, dim: 0);
                seek = seek.repeat_interleave(generation_config.num_return_sequences, dim: 0);
                max_frames = max_frames.repeat_interleave(generation_config.num_return_sequences, dim: 0);
                init_tokens = init_tokens.repeat_interleave(generation_config.num_return_sequences, dim: 0);
                generation_config.num_return_sequences = 1;
            }
            else
            {
                cur_bsz = batch_size;
                batch_idx_map = RangeHelper.GetRange((int)cur_bsz).ToList();
                do_condition_on_prev_tokens = Enumerable.Repeat(condition_on_prev_tokens, (int)cur_bsz).ToArray();
            }

            return (
                    batch_idx_map,
                    cur_bsz,
                    input_features,
                    seek,
                    max_frames,
                    init_tokens,
                    do_condition_on_prev_tokens
                );
        }

        private (torch.Tensor, torch.Tensor) _retrieve_max_frames_and_seek(long batch_size, torch.Tensor attention_mask, long total_input_frames, bool is_shortform)
        {
            torch.Tensor max_frames = null;
            torch.Tensor seek = null;

            if (batch_size > 1 && !is_shortform && attention_mask is null)
            {
                throw new ValueError("When doing batched long-form audio transcription, make sure to pass an `attention_mask`. You can retrieve the `attention_mask` by doing `processor(audio, ..., return_attention_mask=True)` ");
            }
            else if (batch_size > 1 && !is_shortform)
            {
                max_frames = attention_mask.sum(-1).cpu().to(torch.@long);
                seek = torch.zeros([batch_size], dtype: torch.@long);
            }
            else
            {
                max_frames = torch.ones([batch_size], dtype: torch.@long) * total_input_frames;
                seek = torch.zeros([batch_size], dtype: torch.@long);
            }

            return (max_frames, seek);
        }

        private void _set_condition_on_prev_tokens(bool? condition_on_prev_tokens, GenerationConfig generation_config)
        {
            condition_on_prev_tokens = condition_on_prev_tokens ?? generation_config.condition_on_prev_tokens;

            generation_config.condition_on_prev_tokens = condition_on_prev_tokens;
        }

        private LogitsProcessorList _retrieve_logit_processors(GenerationConfig generation_config, LogitsProcessorList logits_processor, long begin_index, long num_beams, dynamic device)
        {
            if (generation_config.return_timestamps is true)
            {
                var timestamp_processor = new WhisperTimeStampLogitsProcessor(generation_config, begin_index: begin_index);

                if (logits_processor is null)
                {
                    logits_processor = new LogitsProcessorList();
                }

                logits_processor.Insert(0, timestamp_processor);
            }

            if (generation_config.suppress_tokens is not null)
            {
                var suppress_tokens_processor = new SuppressTokensLogitsProcessor(generation_config.suppress_tokens, device: device);

                if (logits_processor is null)
                {
                    logits_processor = new LogitsProcessorList();
                }

                logits_processor.Insert(0, suppress_tokens_processor);

                generation_config.suppress_tokens = null;
            }

            if (generation_config.begin_suppress_tokens is not null)
            {
                var begin_suppress_processor = new SuppressTokensAtBeginLogitsProcessor(generation_config.begin_suppress_tokens, begin_index: begin_index, device: device);

                if (logits_processor is null)
                {
                    logits_processor = new LogitsProcessorList();
                }

                logits_processor.Insert(0, begin_suppress_processor);

                generation_config.begin_suppress_tokens = null;
            }

            if (generation_config.no_speech_threshold is not null)
            {
                var no_speech_detector = new WhisperNoSpeechDetection(
                    no_speech_token: generation_config.no_timestamps_token_id.Value - 1,
                    begin_index: begin_index,
                    scores_is_logprobs: num_beams > 1);

                if (logits_processor is null)
                {
                    logits_processor = new LogitsProcessorList();
                }

                logits_processor.Insert(0, no_speech_detector);

                no_speech_detector.model = this;
            }

            return logits_processor;
        }

        private void _check_decoder_input_ids(Dictionary<string, dynamic> kwargs)
        {
            var decoder_input_ids = kwargs.get<dynamic>("decoder_input_ids", null);
            var assistant_model = kwargs.get<dynamic>("assistant_model", null);

            if (decoder_input_ids is not null && assistant_model is not null)
            {
                throw new ValueError("Passing `decoder_input_ids` is deprecated. Consider passing `prompt_ids` instead.");
            }
        }

        private torch.Tensor _retrieve_init_tokens(GenerativePreTrainedModel gmodel, torch.Tensor input_features, long batch_size, GenerationConfig generation_config, WhisperConfig config, long? num_segment_frames, Dictionary<string, dynamic> kwargs)
        {
            // short function to replace num with a itr in lst
            Func<List<long?>, long?, IEnumerable<long>, List<long?>> replace_or_add = (lst, num, itr) =>
            {
                var found = itr.Any(i => lst.Contains(i));

                if (found)
                {
                    lst = lst.Select(i => itr.Contains(i.Value) ? num : i).ToList();
                }
                else
                {
                    lst.Add(num);
                }

                return lst;
            };

            Func<string, long> language_to_id = (language) =>
            {
                language = language.ToLower();

                string language_token = null;

                if (generation_config.lang_to_id.ContainsKey(language))
                {
                    language_token = language;
                }
                else if (tokenization_whisper.TO_LANGUAGE_CODE.ContainsKey(language))
                {
                    language_token = $"<|{tokenization_whisper.TO_LANGUAGE_CODE[language]}|>";
                }
                else if (tokenization_whisper.TO_LANGUAGE_CODE.Values.Contains(language))
                {
                    language_token = $"<|{language}|>";
                }
                else
                {
                    var is_language_code = language.Length == 2;

                    throw new ValueError($"Unsupported language: {language}. Language should be one of:" +
                                         $" {(is_language_code ? tokenization_whisper.TO_LANGUAGE_CODE.Values.ToFridenlyString() : tokenization_whisper.TO_LANGUAGE_CODE.Keys.ToFridenlyString())}.");
                }

                if (!generation_config.lang_to_id.ContainsKey(language_token))
                {
                    throw new ValueError($"{language_token} is not supported by this specific model as it is not in the " +
                                         "`generation_config.lang_to_id`. (You should just add it to the generation config)");
                }

                return generation_config.lang_to_id[language_token];
            };

            var task = generation_config.task;
            var language = generation_config.language;
            List<long?> init_tokens = [generation_config.decoder_start_token_id];

            // TL;DR we silently ignore `forced_decoder_ids` (old flag) when `task` or `language` (new flags) are set.
            // `forced_decoder_ids` is an old generation config attribute that is now deprecated in favor of `task` and
            // `language` (see https://github.com/huggingface/transformers/pull/28687). Nevertheless, keep in mind that
            // the original checkpoints all contain this attribute, and thus we should maintain backwards compatibility.
            if (task is null && language is null)
            {
                var forced_decoder_ids = generation_config.forced_decoder_ids;

                // fallback: check the model config for forced_decoder_ids
                if (forced_decoder_ids is null && config.forced_decoder_ids.HasValue())
                {
                    forced_decoder_ids = config.forced_decoder_ids;
                }

                if (forced_decoder_ids is not null)
                {
                    LogHelper.LogWarnning("Using custom `forced_decoder_ids` from the (generation) config. This is deprecated in favor of " +
                                          "the `task` and `language` flags/config options.");
                }

                if (forced_decoder_ids is not null && forced_decoder_ids[0][1] is null)
                {
                    LogHelper.LogWarnning("Transcription using a multilingual Whisper will default to language detection followed by " +
                                        "transcription instead of translation to English. This might be a breaking change for your " +
                                        "use case. If you want to instead always translate your audio to English, make sure to pass " +
                                        "`language='en'`. See https://github.com/huggingface/transformers/pull/28687 for more details.");
                }

                if (forced_decoder_ids is not null && forced_decoder_ids[0][0] == 1)
                {
                    var i = 1;

                    while (forced_decoder_ids.Count > 0 && forced_decoder_ids[0][0] == i)
                    {
                        init_tokens = EnumerableHelper.Concat(init_tokens, [forced_decoder_ids[0][1]]);
                        forced_decoder_ids = forced_decoder_ids.Skip(1).ToList();
                        i += 1;
                    }

                    if (forced_decoder_ids.Count > 0)
                    {
                        throw new ValueError($"You are using token ids in `forced_decoder_ids` that do not seem to correctly follow " +
                            $"the prompt pattern of Whisper. Make sure that {forced_decoder_ids.ToFridenlyString()} has an entry for all " +
                            $"indices >= 1 and < {forced_decoder_ids[0][0]}.");
                    }
                }
            }

            var is_lang_id_undefined = init_tokens.Count <= 1 || (init_tokens.Count > 1 && init_tokens[1] is null);
            List<string> languages = null;

            // Make sure language is a list of strings of the correct length
            if (ObjectHelper.IsListOrTuple(language))
            {
                if ((language as List<string>).Any(item => string.IsNullOrEmpty(item)))
                {
                    throw new TypeError("Expected `language` to be `None`, a single string (e.g. `'en'`), or a list of strings with " +
                         "length equal to the batch size (e.g. `('en', 'fr')` for a batch size of 2). Got a list " +
                         "containing `None`.");
                }

                var len = LengthHelper.GetLength(language);

                if (len != batch_size)
                {
                    throw new ValueError("When passing a list of languages, the length of the list must match the batch size. " +
                        $"Expected length of {batch_size}, but got {len} languages.");
                }

                languages = language as List<string>;
            }
            else if (language is null)
            {
                // Language will be detected for each item in batch
                languages = Enumerable.Repeat<string>(null, (int)batch_size).ToList();
            }
            else
            {
                languages = [language as string];  // Use a length-1 list now, broadcast later
            }

            // Separate init_tokens for each language
            var init_tokens_list = languages.Select(item => init_tokens.ToList()).ToList();

            // Update init_tokens with languages
            List<long> lang_ids = null;

            if (language is not null)
            {
                lang_ids = languages.Select(l => language_to_id(l)).ToList();
            }
            else if (is_lang_id_undefined)
            {
                // language is not defined or intentionally set to `None` to trigger language detection
                var result = this.detect_language(gmodel,
                                input_features: input_features,
                                encoder_outputs: kwargs.get<dynamic>("encoder_outputs", null),
                                generation_config: generation_config,
                                num_segment_frames: num_segment_frames
                            ).tolist();

                lang_ids = (TorchHelper.GetInt64Array(result) as long[]).ToList();
            }

            if (lang_ids is not null)
            {
                // append or replace lang_ids to init_token
                foreach (var i in RangeHelper.GetRange(init_tokens_list.Count))
                {
                    if (init_tokens_list[i].Count > 1)
                    {
                        init_tokens_list[i][1] = lang_ids[i];
                    }
                    else
                    {
                        init_tokens_list[i].Add(lang_ids[i]);
                    }
                }
            }

            languages = null;
            long? task_id = null;

            // Update init_tokens with task
            foreach (var i in RangeHelper.GetRange(init_tokens_list.Count))
            {
                if (task is not null)
                {
                    if (tokenization_whisper.TASK_IDS.Contains(task))
                    {
                        init_tokens_list[i].Add(generation_config.task_to_id[generation_config.task]);

                        task_id = generation_config.task_to_id[generation_config.task];

                        //if task is defined it'll overwrite task ids that might have already been defined via the generation_config
                        replace_or_add(init_tokens_list[i], task_id, generation_config.task_to_id.Values.Select(item=>(long)item));
                    }
                    else
                    {
                        throw new ValueError($"The `{task}` task is not supported. The task should be one of `{tokenization_whisper.TASK_IDS.ToFridenlyString()}`");
                    }
                }
                else if (language is not null && generation_config.task_to_id.HasValue())
                {
                    // if language is defined, but no task id is in `init_tokens`, default to transcribe
                    if (!generation_config.task_to_id.Values.Any(ti => init_tokens_list[i].Contains(ti)))
                    {
                        init_tokens_list[i].Add(generation_config.task_to_id["transcribe"]);
                    }
                }

                if (generation_config.return_timestamps != true
                    && init_tokens_list[i].LastOrDefault() != generation_config.no_timestamps_token_id)
                {
                    init_tokens_list[i].Add(generation_config.no_timestamps_token_id);
                }
                else if (generation_config.return_timestamps == true
                    && init_tokens_list[i].LastOrDefault() == generation_config.no_timestamps_token_id)
                {
                    LogHelper.LogInfo("<|notimestamps|> prompt token is removed from generation_config since `return_timestamps` is set to `'True'`.");

                    init_tokens_list[i] = init_tokens_list[i].SkipLast(1).ToList();
                }

                // let's make sure we don't pass `None` tokens as prompt tokens
                init_tokens_list[i] = init_tokens_list[i].Where(t => t is not null).ToList();
            }

            var tokenList = ArrayHelper.ToRectangular<long>(init_tokens_list.Select(item => item.ToArray().Select(t=>t.Value).ToArray()).ToArray());

            return torch.as_tensor(tokenList, dtype: torch.@long, device: this.model.device).expand(batch_size, -1);
        }

        /// <summary>
        /// Detects language from log-mel input features or encoder_outputs
        /// </summary>
        /// <param name="input_features"></param>
        /// <param name="encoder_outputs"></param>
        /// <param name="generation_config"></param>
        /// <param name="num_segment_frames"></param>
        /// <returns></returns>
        public torch.Tensor detect_language(GenerativePreTrainedModel gmodel, torch.Tensor input_features = null, dynamic encoder_outputs = null, GenerationConfig generation_config = null, long? num_segment_frames = 3000)
        {
            Dictionary<string, dynamic> inputs = null;
            long batch_size = 0;

            if (input_features is null && encoder_outputs is null)
            {
                throw new ValueError("You have to specify either `input_features` or `encoder_outputs`");
            }
            else if (input_features is not null && encoder_outputs is not null)
            {
                throw new ValueError("Make sure to specify only one of `input_features` or `encoder_outputs` - not both!");
            }
            else if (input_features is not null)
            {
                inputs = new Dictionary<string, dynamic>() { { "input_features", input_features[torch.TensorIndex.Colon, torch.TensorIndex.Colon, ..(int)num_segment_frames] } };
                batch_size = input_features.shape[0];
            }
            else if (encoder_outputs is not null)
            {
                inputs = new Dictionary<string, dynamic>() { { "encoder_outputs", encoder_outputs } };
                batch_size = encoder_outputs is BaseModelOutput ? encoder_outputs[0].shape[0] : encoder_outputs[0];
            }

            generation_config = generation_config ?? this.generation_config;

            var decoder_input_ids = torch.ones([batch_size, 1], device: this.model.device, dtype: torch.@long) * generation_config.decoder_start_token_id;

            torch.Tensor logits = null;

            using (torch.no_grad())
            {
                Seq2SeqLMOutput result = (gmodel.model as WhisperForConditionalGeneration).forward(
                                input_features: inputs.get<torch.Tensor>("input_features"),
                                attention_mask: inputs.get<torch.Tensor>("attention_mask"),
                                decoder_attention_mask: inputs.get<torch.Tensor>("decoder_attention_mask"),
                                encoder_outputs: inputs.get<torch.Tensor>("encoder_outputs"),
                                decoder_position_ids: inputs.get<torch.Tensor>("decoder_position_ids"),
                                decoder_inputs_embeds: inputs.get<torch.Tensor>("decoder_inputs_embeds"),
                                past_key_values: inputs.get<Cache>("past_key_values"),
                                decoder_input_ids: decoder_input_ids,
                                use_cache: false
                                );

                logits = result.logits[TensorIndex.Colon, -1];
            }

            var non_lang_mask = torch.ones_like(logits[0], dtype: torch.@bool);

            var mask = torch.tensor(generation_config.lang_to_id.Values.ToArray());

            non_lang_mask[mask] = false;

            //logits[TensorIndex.Colon, non_lang_mask] = float.NegativeInfinity; ////to do

            logits.masked_fill_(non_lang_mask, -np.inf);            

            var lang_ids = logits.argmax(-1);

            return lang_ids;
        }

        private void _set_prompt_condition_type(GenerationConfig generation_config, string prompt_condition_type)
        {
            string[] allowed_cond_types = ["first-segment", "all-segments"];

            // default to "first-segment"
            prompt_condition_type = prompt_condition_type ?? allowed_cond_types[0];

            if (!allowed_cond_types.Contains(prompt_condition_type))
            {
                throw new ValueError($"`prompt_condition_type={prompt_condition_type} does not exist. Make sure to set `prompt_condition_type` to one of {allowed_cond_types.ToFridenlyString()}");
            }

            if (generation_config.condition_on_prev_tokens is not true && prompt_condition_type == "all-segments")
            {
                throw new ValueError("Make sure to set `condition_on_prev_tokens=True` when setting `prompt_condition_type='all-segments'`.");
            }

            generation_config.prompt_condition_type = prompt_condition_type;
        }

        private void _set_thresholds_and_condition(GenerationConfig generation_config, float? logprob_threshold, float? compression_ratio_threshold,
                                                   float? no_speech_threshold, bool? condition_on_prev_tokens)
        {
            generation_config.logprob_threshold = logprob_threshold ?? generation_config.logprob_threshold;
            generation_config.compression_ratio_threshold = compression_ratio_threshold ?? generation_config.compression_ratio_threshold;
            generation_config.no_speech_threshold = no_speech_threshold ?? generation_config.no_speech_threshold;
            generation_config.condition_on_prev_tokens = condition_on_prev_tokens ?? generation_config.condition_on_prev_tokens;


        }

        private void _set_num_frames(bool? return_token_timestamps, GenerationConfig generation_config, torch.Tensor attention_mask, Dictionary<string, dynamic> kwargs)
        {
            if (return_token_timestamps == true)
            {
                if (generation_config.getattr<string>("task", null) == "translate")
                {
                    LogHelper.LogWarnning("Token-level timestamps may not be reliable for task 'translate'.");
                }

                if (!generation_config.hasattr("alignment_heads"))
                {
                    throw new ValueError("Model generation config has no `alignment_heads`, token-level timestamps not available. " +
                                         "See https://gist.github.com/hollance/42e32852f24243b748ae6bc1f985b13a on how to add this property to the generation config.");
                }

                if (attention_mask is not null)
                {
                    generation_config.num_frames = (int?)attention_mask.sum(-1).cpu().item<float>();
                }
                else
                {
                    LogHelper.LogWarnning("When setting `return_token_timestamps` to `True`, make sure to pass an `attention_mask` to get precise token-level timestamps. You can retrieve the `attention_mask` by doing `processor(audio, ..., return_attention_mask=True)` ");

                    generation_config.num_frames = null;
                }
            }
        }

        private void _set_language_and_task(dynamic language, string task, bool? is_multilingual, GenerationConfig generation_config)
        {
            if (is_multilingual is not null)
            {
                if (!generation_config.hasattr("is_multilingual"))
                {
                    throw new ValueError("The generation config is outdated and is thus not compatible with the `is_multilingual` argument " +
                                        "to `generate`. Please update the generation config as per the instructions " +
                                        "https://github.com/huggingface/transformers/issues/25084#issuecomment-1664398224");
                }

                generation_config.is_multilingual = is_multilingual;
            }

            if (generation_config.hasattr("is_multilingual") && generation_config.is_multilingual != true)
            {
                if (task is not null || language is not null)
                {
                    throw new ValueError("Cannot specify `task` or `language` for an English-only model. If the model is intended to be " +
                                         "multilingual, pass `is_multilingual=True` to generate, or update the generation config.");
                }
            }

            if (language is not null)
            {
                if (!generation_config.hasattr("lang_to_id"))
                {
                    throw new ValueError("The generation config is outdated and is thus not compatible with the `language` argument " +
                                        "to `generate`. Please update the generation config as per the instructions " +
                                        "https://github.com/huggingface/transformers/issues/25084#issuecomment-1664398224");
                }

                generation_config.language = language;
            }

            if (task is not null)
            {
                if (!generation_config.hasattr("task_to_id"))
                {
                    throw new ValueError("The generation config is outdated and is thus not compatible with the `task` argument " +
                                        "to `generate`. Please update the generation config as per the instructions " +
                                        "https://github.com/huggingface/transformers/issues/25084#issuecomment-1664398224");
                }

                generation_config.task = task;
            }
        }

        private long? _set_return_timestamps(bool? return_timestamps, bool is_shortform, GenerationConfig generation_config)
        {
            if (return_timestamps is null && generation_config.hasattr("return_timestamps"))
            {
                return_timestamps = generic.isTrueValue(generation_config.getattr<dynamic>("return_timestamps"));
            }

            if (!is_shortform)
            {
                if (return_timestamps == true)
                {
                    throw new ValueError("You have passed more than 3000 mel input features (> 30 seconds) which automatically " +
                        "enables long-form generation which requires the model to predict timestamp tokens. Please " +
                        "either pass `return_timestamps=True` or make sure to pass no more than 3000 mel input features.");
                }

                LogHelper.LogInfo("Setting `return_timestamps=True` for long-form generation.");
                return_timestamps = true;
            }

            if (return_timestamps == true && !generation_config.hasattr("no_timestamps_token_id"))
            {
                throw new ValueError("You are trying to return timestamps, but the generation config is not properly set. " +
                                    "Make sure to initialize the generation config with the correct attributes that are needed such as " +
                                    "`no_timestamps_token_id`. For more details on how to generate the approtiate config, refer to " +
                                    "https://github.com/huggingface/transformers/issues/21878#issuecomment-1451902363");
            }

            generation_config.return_timestamps = return_timestamps;

            long? timestamp_begin = null;

            if (generation_config.hasattr("no_timestamps_token_id"))
            {
                timestamp_begin = generation_config.getattr<long>("no_timestamps_token_id") + 1;
            }
            else
            {
                // BC for models missing the `no_timestamps_token_id` in the generation config when generating short-form
                // with no timestamps. We set the timestamp begin token larger than the vocab size, such that the
                // timestamp condition is never met in the decoding loop
                timestamp_begin = this.config.vocab_size + 1;
            }

            return timestamp_begin;
        }

        private bool? _set_return_outputs(bool? return_dict_in_generate, bool? return_token_timestamps, float? logprob_threshold, GenerationConfig generation_config)
        {
            if (return_dict_in_generate is null)
            {
                return_dict_in_generate = generation_config.return_dict_in_generate;
            }
            else
            {
                generation_config.return_dict_in_generate = return_dict_in_generate;
            }

            generation_config.return_token_timestamps = return_token_timestamps;

            if (return_token_timestamps == true)
            {
                generation_config.return_dict_in_generate = true;
                generation_config.output_attentions = true;
                generation_config.output_scores = true;
            }

            if (logprob_threshold is not null)
            {
                generation_config.return_dict_in_generate = true;
                generation_config.output_scores = true;
            }

            return return_dict_in_generate;
        }

        private (long, long) _retrieve_total_input_frames(torch.Tensor input_features, long input_stride, Dictionary<string, dynamic> kwargs)
        {
            if (input_features is not null)
            {
                return (input_features.shape[0], input_features.shape.LastOrDefault());
            }

            if (kwargs.ContainsKey("encoder_outputs"))
            {
                long[] encoder_outputs_shape = kwargs["encoder_outputs"] is BaseModelOutput ? kwargs["encoder_outputs"][0].shape : kwargs["encoder_outputs"].shape;

                return (encoder_outputs_shape[0], encoder_outputs_shape[1] * input_stride);
            }

            throw new ValueError("Make sure to provide either `input_features` or `encoder_outputs` to `generate`.");
        }        
    }
}
