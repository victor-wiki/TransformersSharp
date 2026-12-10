using NumSharp;
using SharpUtility.Extension;
using SharpUtility.Helper;
using TorchSharp;
using TorchSharpUtility.Helper;
using TransformersSharp.Extension;
using TransformersSharp.feature_extraction_utils;
using TransformersSharp.utils;
using static TorchSharp.torch;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.models.whisper
{
    public class WhisperFeatureExtractor : SequenceFeatureExtractor
    {
        public override string[] model_input_names => ["input_features"];

        public int n_fft { get; set; }
        public int hop_length { get; set; }
        public int chunk_length { get; set; }
        public int n_samples { get; set; }
        public int nb_max_frames { get; set; }
        public float dither { get; set; }
        public NDArray mel_filters { get; set; }

        public WhisperFeatureExtractor(int feature_size = 80, int sampling_rate = 16000, int hop_length = 160, int chunk_length = 30, int n_fft = 400,
                    float padding_value = 0.0f, float dither = 0.0f, bool return_attention_mask = false, Dictionary<string, dynamic> kwargs = null)
            : base(feature_size, sampling_rate, padding_value: padding_value, kwargs: kwargs)
        {
            this.return_attention_mask = return_attention_mask;

            this.n_fft = n_fft;
            this.hop_length = hop_length;
            this.chunk_length = chunk_length;
            this.n_samples = chunk_length * sampling_rate;
            this.nb_max_frames = this.n_samples; // hop_length
            this.sampling_rate = sampling_rate;
            this.dither = dither;

            this.mel_filters = audio_utils.mel_filter_bank(num_frequency_bins: 1 + (int)Math.Floor(n_fft / 2.0f),
                                num_mel_filters: feature_size,
                                min_frequency: 0.0f,
                                max_frequency: 8000.0f,
                                sampling_rate: sampling_rate,
                                norm: "slaney",
                                mel_scale: "slaney");
        }

        public BatchFeature call(dynamic raw_speech, bool truncation = true, int? pad_to_multiple_of = null, string return_tensors = null,
            bool? return_attention_mask = null, string padding = "max_length", long? max_length = null, int? sampling_rate = null,
            bool? do_normalize = null, string device = "cpu", Dictionary<string, dynamic> kwargs = null)
        {
            if (sampling_rate is not null)
            {
                if (sampling_rate != this.sampling_rate)
                {
                    throw new ValueError($"The model corresponding to this feature extractor: {this.GetName()} was trained using a" +
                                         $" sampling rate of {this.sampling_rate}. Please make sure that the provided `raw_speech` input" +
                                         $" was sampled with {this.sampling_rate} and not {sampling_rate}.");
                }
            }
            else
            {
                LogHelper.LogWarnning($"It is strongly recommended to pass the `sampling_rate` argument to `{this.GetName()}()`. " +
                                      "Failing to do so can result in silent errors that might be hard to debug.");
            }

            var is_batched_numpy = raw_speech is NDArray && raw_speech.shape.Length > 1;

            if (is_batched_numpy && raw_speech.shape.Length > 2)
            {
                throw new ValueError($"Only mono-channel audio is supported for input to {this.GetName}");
            }

            var is_batched = is_batched_numpy || (ObjectHelper.IsListOrTuple(raw_speech) && (ObjectHelper.IsListOrTuple(raw_speech[0]) || raw_speech[0] is NDArray));

            if (is_batched)
            {
                raw_speech = (raw_speech as List<dynamic>).Select(speech => np.asarray(TorchHelper.Get2DimensonArray<float>(speech), dtype: np.float32).T).ToList();
            }
            else if (!is_batched && !(raw_speech is NDArray))
            {
                raw_speech = np.asarray(raw_speech, dtype: np.float32);
            }
            else if (raw_speech is NDArray && raw_speech.dtype == np.float64)
            {
                raw_speech = raw_speech.astype(np.float32);
            }

            // always return batch
            if (!is_batched)
            {
                raw_speech = new List<NDArray>() { np.expand_dims(raw_speech,axis:0).T };
            }

            var batched_speech = new BatchFeature(new Dictionary<string, dynamic>() { { "input_features", raw_speech } });

            // convert into correct format for padding
            BatchFeature padded_inputs = this.pad(
                batched_speech,
                padding: padding,
                max_length: max_length > 0 ? max_length : this.n_samples,
                truncation: truncation,
                pad_to_multiple_of: pad_to_multiple_of,
                return_attention_mask: return_attention_mask == true || do_normalize == true
            );

            // zero-mean and unit-variance normalization
            if (do_normalize == true)
            {
                padded_inputs["input_features"] = this.zero_mean_unit_var_norm(
                   padded_inputs["input_features"],
                   attention_mask: padded_inputs["attention_mask"],
                   padding_value: this.padding_value ?? 0
               );
            }

            // make sure list is in array format
            dynamic input_features = padded_inputs.get<dynamic>("input_features").transpose(2, 0, 1);

            dynamic fetature = input_features[0] is torch.Tensor ? TorchHelper.TensorToNDArray<float>(input_features[0]) : input_features[0];

            input_features = import_utils.is_torch_available()
                 ? this._torch_extract_fbank_features(fetature, device)
                 : this._np_extract_fbank_features(fetature, device);

            if (ObjectHelper.IsList(input_features[0]))
            {
                padded_inputs["input_features"] = (input_features as List<dynamic>).Select(feature => np.asarray(feature, dtype: np.float32)).ToList();
            }
            else
            {
                padded_inputs["input_features"] = input_features;
            }

            if (return_attention_mask == true)
            {
                // rescale from sample (48000) to feature (3000)
                var rescaled_attention_mask = padded_inputs["attention_mask"][$":,::{this.hop_length}"];

                // The STFT computation produces L//hop_length + 1 frames, but we skip the last frame (see `_torch_extract_fbank_features`).
                // This means we need to trim the rescaled attention mask to match the actual number of frames (L//hop_length) when the input length
                // is not perfectly divisible by the hop length.
                if(padded_inputs["attention_mask"].shape[1] % this.hop_length != 0)
                {
                    rescaled_attention_mask = rescaled_attention_mask[":, :-1"];
                }

                padded_inputs["attention_mask"] = rescaled_attention_mask;
            }

            if(return_tensors is not null)
            {
                padded_inputs = padded_inputs.convert_to_tensors(return_tensors);
            }

            return padded_inputs;
        }

        /// <summary>
        ///  Compute the log-mel spectrogram of the audio using PyTorch's GPU-accelerated STFT implementation with batching,
        ///  yielding results similar to cpu computing with 1e-5 tolerance.
        /// </summary>
        /// <param name="waveform"></param>
        /// <param name="device"></param>
        /// <returns></returns>
        private NDArray _torch_extract_fbank_features(NDArray waveform_array, string device = "cpu")
        {
            torch.Tensor waveform = TorchHelper.NDArrayToTensor<float>(waveform_array).to(device);
            var window = torch.hann_window(this.n_fft, device: device);

            // Note: it would be better to dither the chunked waveform,
            // so overlapping signal does not get the same dithering.
            // But, chunking is happening inside pytorch, so it is here.

            if (this.dither != 0.0)
            {
                waveform += this.dither * torch.randn(waveform.shape, dtype: waveform.dtype, device: waveform.device);
            }

            var stft = torch.stft(waveform, this.n_fft, this.hop_length, window: window, return_complex: true);

            // `stft[..., :-1]` is a non-contiguous view; on some CPU backends the
            // downstream `mel_filters.T @ magnitudes` matmul hits a slow strided
            // path (observed ~8x slower). Forcing contiguity here is cheap and
            // keeps the matmul on the fast path.
            var magnitudes = (torch.pow(stft[TensorIndex.Ellipsis, ..^1].abs(), 2)).contiguous();

            var mel_filters = TorchHelper.NDArrayToTensor<float>(this.mel_filters).to(device);
            var mel_spec = mel_filters.T.matmul(magnitudes);

            var log_spec = torch.clamp(mel_spec, min: 1e-10).log10();

            if (waveform.dim() == 2)
            {
                var max_val = log_spec.max(dim: 2, keepdim: true).Item1.max(dim: 1, keepdim: true).Item1;
                log_spec = torch.maximum(log_spec, max_val - 8.0);
            }
            else
            {
                log_spec = torch.maximum(log_spec, log_spec.max() - 8.0);
            }

            log_spec = (log_spec + 4.0) / 4.0;

            if (device != "cpu")
            {
                log_spec = log_spec.detach().cpu();
            }

            return TorchHelper.TensorToNDArray<float>(log_spec);
        }

        /// <summary>
        /// Compute the log-mel spectrogram of the provided audio, gives similar results to Whisper's original torch
        /// implementation with 1e-5 tolerance.
        /// </summary>
        /// <param name="waveform_batch"></param>
        /// <param name="device"></param>
        /// <returns></returns>
        private NDArray _np_extract_fbank_features(NDArray waveform_batch, string device)
        {
            if (device != "cpu")
            {
                throw new ValueError($"Got device `{device}` for feature extraction, but feature extraction on CUDA accelerator " +
                                    "devices requires torch, which is not installed. Either set `device='cpu'`, or " +
                                    "install torch according to the official instructions: https://pytorch.org/get-started/locally/");
            }

            var log_spec_batch = new List<NDArray>();

            foreach (NDArray waveform in waveform_batch)
            {
                var log_spec = audio_utils.spectrogram(
                   waveform,
                   audio_utils.window_function(this.n_fft, "hann"),
                   frame_length: this.n_fft,
                   hop_length: this.hop_length,
                   power: 2.0f,
                   dither: this.dither,
                   mel_filters: this.mel_filters,
                   log_mel: "log10"
                );

                log_spec = log_spec[":, :-1"];
                log_spec = np.maximum(log_spec, log_spec.max() - 8.0);
                log_spec = (log_spec + 4.0) / 4.0;

                log_spec_batch.Add(log_spec);
            }

            return np.array(log_spec_batch.ToArray());
        }

        /// <summary>
        /// Every array in the list is normalized to have zero mean and unit variance
        /// </summary>
        /// <param name="input_values"></param>
        /// <param name="attention_mask"></param>
        /// <param name="padding_value"></param>
        /// <returns></returns>
        public List<dynamic> zero_mean_unit_var_norm(dynamic input_values, dynamic attention_mask, float padding_value = 0.0f)
        {
            List<dynamic> normed_input_values = null;

            if (attention_mask is not null)
            {
                attention_mask = np.array(attention_mask as dynamic, np.int32);

                normed_input_values = new List<dynamic>();

                var attention_mask_arrary = attention_mask.sum(-1);

                for(var i=0;i< input_values.Count;i++) 
                {
                    var vector = input_values[i];
                    var length = attention_mask_arrary[i];

                    var normed_slice = (vector - vector[..length].mean()) / np.sqrt(vector[..length].var() + 1e-7);

                    if (length < normed_slice.shape[0])
                    {
                        normed_slice[length..] = padding_value;
                    }

                    normed_input_values.Add(normed_slice);
                }
            }
            else
            {
                normed_input_values = (input_values as List<dynamic>).Select(x => (x - x.mean()) / np.sqrt(x.var() + 1e-7)).ToList();
            }

            return normed_input_values;
        }
    }
}