using NumSharp;
using NumSharp.Backends.Iteration;
using PyException.common;
using SharpUtility.Helper;
using System.Timers;
using TorchSharp;
using TransformersSharp.Helper;
using TransformersSharp.tokenization;
using static Tensorboard.CostGraphDef.Types;
using static TorchSharp.torch.optim.lr_scheduler.impl.CyclicLR;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.utils
{
    public class audio_utils
    {
        /// <summary>
        /// Ensure that the output is a list of audio.
        /// </summary>
        /// <param name="audio"></param>
        /// <returns></returns>
        public static dynamic make_list_of_audio(dynamic audio)
        {
            // If it's a list of audios, it's already in the right format
            if (ObjectHelper.IsListOrTuple(audio) && is_valid_list_of_audio(audio)) ////to do
            {
                return audio;
            }

            // If it's a single audio, convert it to a list of
            if (is_valid_audio(audio))
            {
                return new List<dynamic>() { audio };
            }

            throw new ValueError("Invalid input type. Must be a single audio or a list of audio");
        }

        public static bool is_valid_list_of_audio(dynamic audio)
        {
            return audio is not null && (audio as List<dynamic>).All(item => is_valid_audio(item));
        }

        public static bool is_valid_audio(dynamic audio)
        {
            return generic.is_numpy_array(audio)
                || generic.is_torch_tensor(audio)
                || (ObjectHelper.IsListOrTuple(audio) && audio[0] is float);
        }

        /// <summary>
        /// Creates a frequency bin conversion matrix used to obtain a mel spectrogram. This is called a *mel filter bank*, and
        /// various implementation exist, which differ in the number of filters, the shape of the filters, the way the filters
        /// are spaced, the bandwidth of the filters, and the manner in which the spectrum is warped. The goal of these
        /// features is to approximate the non-linear human perception of the variation in pitch with respect to the frequency.
        /// </summary>
        /// <param name="num_frequency_bins"></param>
        /// <param name="num_mel_filters"></param>
        /// <param name="min_frequency"></param>
        /// <param name="max_frequency"></param>
        /// <param name="sampling_rate"></param>
        /// <param name="norm"></param>
        /// <param name="mel_scale"></param>
        /// <param name="triangularize_in_mel_space"></param>
        /// <returns></returns>
        public static NDArray mel_filter_bank(int num_frequency_bins, int num_mel_filters, float min_frequency, float max_frequency,
                                              int sampling_rate, string norm = null, string mel_scale = "htk", bool triangularize_in_mel_space = false)
        {
            if (norm is not null && norm != "slaney")
            {
                throw new ValueError(@"norm must be one of None or ""slaney""");
            }

            if (num_frequency_bins < 2)
            {
                throw new ValueError($"Require num_frequency_bins: {num_frequency_bins} >= 2");
            }

            if (min_frequency > max_frequency)
            {
                throw new ValueError($"Require min_frequency: {min_frequency} <= max_frequency: {max_frequency}");
            }

            // center points of the triangular mel filters
            dynamic mel_min = hertz_to_mel(min_frequency, mel_scale: mel_scale);
            dynamic mel_max = hertz_to_mel(max_frequency, mel_scale: mel_scale);
            var mel_freqs = np.linspace((float)mel_min, (float)mel_max, num_mel_filters + 2);
            var filter_freqs = mel_to_hertz(mel_freqs, mel_scale: mel_scale);

            dynamic fft_freqs = num_frequency_bins;

            if (triangularize_in_mel_space)
            {
                // frequencies of FFT bins in Hz, but filters triangularized in mel space
                var fft_bin_width = sampling_rate * 1.0 / ((num_frequency_bins - 1) * 2);
                fft_freqs = hertz_to_mel(fft_bin_width * np.arange(num_frequency_bins), mel_scale = mel_scale);
                filter_freqs = mel_freqs;
            }
            else
            {
                // frequencies of FFT bins in Hz
                fft_freqs = np.linspace(0, Math.Floor(sampling_rate / 2.0), num_frequency_bins);
            }

            NDArray mel_filters = _create_triangular_filter_bank(fft_freqs, filter_freqs);

            if (norm is not null && norm == "slaney")
            {
                // Slaney-style mel is scaled to be approx constant energy per channel
                var enorm = 2.0 / (filter_freqs[$"2:{num_mel_filters + 2} "] - filter_freqs[$":{num_mel_filters}"]);
                mel_filters *= np.expand_dims(enorm, 0);
            }

            if ((mel_filters.max(axis: 0) == 0.0).any().item<bool>())
            {
                LogHelper.LogWarnning("At least one mel filter has all zero values. " +
                    $"The value for `num_mel_filters` ({num_mel_filters}) may be set too high. " +
                    $"Or, the value for `num_frequency_bins` ({num_frequency_bins}) may be set too low.");
            }

            return mel_filters;
        }

        /// <summary>
        /// Creates a triangular filter bank.
        /// </summary>
        /// <param name="fft_freqs"></param>
        /// <param name="filter_freqs"></param>
        /// <returns></returns>
        private static NDArray _create_triangular_filter_bank(NDArray fft_freqs, NDArray filter_freqs)
        {
            var filter_diff = np.diff(filter_freqs);
            var slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1);
            var down_slopes = -slopes[":, :-2"] / filter_diff[":-1"];
            var up_slopes = slopes[":, 2:"] / filter_diff["1:"];

            return np.maximum(np.zeros(1), np.minimum(down_slopes, up_slopes));
        }

        /// <summary>
        /// Convert frequency from hertz to mels.
        /// </summary>
        /// <param name="freq"></param>
        /// <param name="mel_scale"></param>
        /// <returns></returns>
        public static dynamic hertz_to_mel(dynamic freq, string mel_scale = "htk")
        {
            if (!ArrayHelper.GetArray("slaney", "htk", "kaldi").Contains(mel_scale))
            {
                throw new ValueError(@"mel_scale should be one of ""htk"", ""slaney"" or ""kaldi"".");
            }

            if (mel_scale == "htk")
            {
                return 2595.0f * np.log10(1.0f + (freq / 700.0f));
            }
            else if (mel_scale == "kaldi")
            {
                return 1127.0f * np.log(1.0f + (freq / 700.0f));
            }

            var min_log_hertz = 1000.0f;
            var min_log_mel = 15.0f;
            var logstep = 27.0f / np.log(6.4f);
            var mels = 3.0f * freq / 200.0f;

            if (freq is NDArray nd)
            {
                var log_region = nd >= min_log_hertz;
                mels[log_region] = min_log_mel + np.log(freq[log_region] / min_log_hertz) * logstep;
            }
            else if (freq >= min_log_hertz)
            {
                mels = min_log_mel + np.log(freq / min_log_hertz) * logstep;
            }

            return mels;
        }

        /// <summary>
        /// Convert frequency from mels to hertz.
        /// </summary>
        /// <param name="mels"></param>
        /// <param name="mel_scale"></param>
        /// <returns></returns>
        public static dynamic mel_to_hertz(dynamic mels, string mel_scale = "htk")
        {
            if (!ArrayHelper.GetArray("slaney", "htk", "kaldi").Contains(mel_scale))
            {
                throw new ValueError(@"mel_scale should be one of ""htk"", ""slaney"" or ""kaldi"".");
            }

            if (mel_scale == "htk")
            {
                return 700.0 * (np.power(10, mels / 2595.0) - 1.0);
            }
            else if (mel_scale == "kaldi")
            {
                return 700.0 * (np.exp(mels / 1127.0) - 1.0);
            }

            var min_log_hertz = 1000.0f;
            var min_log_mel = 15.0f;
            var logstep = np.log(6.4f) / 27.0f;
            var freq = 200.0f * mels / 3.0f;

            if (mels is NDArray nd)
            {
                var log_region = nd >= min_log_mel;
                freq[log_region] = min_log_hertz * np.exp(logstep * (mels[log_region] - min_log_mel));
            }
            else if (mels >= min_log_mel)
            {
                freq = min_log_hertz * np.exp(logstep * (mels - min_log_mel));
            }

            return freq;
        }

        /// <summary>
        /// Calculates a spectrogram over one waveform using the Short-Time Fourier Transform.
        /// 
        /// This function can create the following kinds of spectrograms:
        /// </summary>
        /// <param name=""></param>
        /// <param name=""></param>
        /// <param name="window"></param>
        /// <param name="frame_length"></param>
        /// <param name="hop_length"></param>
        /// <param name="fft_length"></param>
        /// <param name="power"></param>
        /// <param name="center"></param>
        /// <param name="pad_mode"></param>
        /// <param name="onesided"></param>
        /// <param name="dither"></param>
        /// <param name="preemphasis"></param>
        /// <param name="mel_filters"></param>
        /// <param name="mel_floor"></param>
        /// <param name="log_mel"></param>
        /// <param name="reference"></param>
        /// <param name="min_value"></param>
        /// <param name="db_range"></param>
        /// <param name="remove_dc_offset"></param>
        /// <param name="dtype"></param>
        /// <returns></returns>
        public static NDArray spectrogram(
                NDArray waveform,
                NDArray window,
                int frame_length,
                int hop_length,
                int? fft_length = null,
                float? power = 1.0f,
                bool center = true,
                string pad_mode = "reflect",
                bool onesided = true,
                float dither = 0.0f,
                float? preemphasis = null,
                NDArray mel_filters = null,
                double mel_floor = 1e-10,
                string log_mel = null,
                float reference = 1.0f,
                double min_value = 1e-10,
                float? db_range = null,
                bool remove_dc_offset = false,
                DType dtype = null)
        {
            dtype ??= np.float32;

            var window_length = LengthHelper.GetNDArrayLength(window);

            if (fft_length is null)
            {
                fft_length = frame_length;
            }

            if (frame_length > fft_length)
            {
                throw new ValueError($"frame_length ({frame_length}) may not be larger than fft_length ({fft_length})");
            }

            if (window_length != frame_length)
            {
                throw new ValueError($"Length of the window ({window_length}) must equal frame_length ({frame_length})");
            }

            if (hop_length <= 0)
            {
                throw new ValueError("hop_length must be greater than zero");
            }

            if (waveform.ndim != 1)
            {
                throw new ValueError($"Input waveform must have only one dimension, shape is {waveform.shape}");
            }

            if (np.iscomplexobj(waveform))
            {
                throw new ValueError("Complex-valued input waveforms are not currently supported");
            }

            if (power is null && mel_filters is not null)
            {
                throw new ValueError("You have provided `mel_filters` but `power` is `None`. Mel spectrogram computation is not yet supported for complex-valued spectrogram." +
                                    "Specify `power` to fix this issue.");
            }

            // center pad the waveform
            if (center)
            {
                int[] padding = [(int)Math.Floor(frame_length / 2.0), (int)Math.Floor(frame_length / 2.0)];
                waveform = np.pad(waveform, padding, mode: pad_mode);
            }

            // promote to float64, since np.fft uses float64 internally
            waveform = waveform.astype(np.float64);
            window = window.astype(np.float64);

            // split waveform into frames of frame_length size
            var num_frames = (int)(1 + np.floor((waveform.size - frame_length) * 1.0 / hop_length));

            var num_frequency_bins = onesided ? (int)Math.Floor(fft_length.Value / 2.0) + 1 : fft_length;
            var spectrogram = np.empty(new Shape([num_frames, num_frequency_bins.Value]), dtype: DType.Complex);

            // rfft is faster than fft
            Delegate fft_func = onesided ? np.fft.rfft : np.fft.fft;
            var buffer = np.zeros(fft_length.Value);

            var timestep = 0;

            foreach (var frame_idx in RangeHelper.GetRange(num_frames))
            {
                buffer[..frame_length] = waveform[$"{timestep}:{timestep + frame_length}"];

                if (dither != 0.0)
                {
                    buffer[..frame_length] += dither * np.random.randn(frame_length);
                }

                if (remove_dc_offset)
                {
                    buffer[..frame_length] = buffer[..frame_length] - buffer[..frame_length].mean();
                }

                if (preemphasis is not null)
                {
                    buffer[1..frame_length] -= preemphasis * buffer[..(frame_length - 1)];
                    buffer[0] *= 1 - preemphasis;
                }

                buffer[..frame_length] *= window;

                spectrogram[frame_idx] = fft_func.DynamicInvoke([buffer]) as NDArray;

                timestep += hop_length;
            }

            // note: ** is much faster than np.power
            if (power is not null)
            {
                spectrogram = np.power(np.abs(spectrogram, dtype: np.float64), power);
            }

            spectrogram = spectrogram.T;

            if (mel_filters is not null)
            {
                spectrogram = np.maximum(mel_floor, np.dot(mel_filters.T, spectrogram));
            }

            if (power is not null && log_mel is not null)
            {
                if (log_mel == "log")
                {
                    spectrogram = np.log(spectrogram);
                }
                else if (log_mel == "log10")
                {
                    spectrogram = np.log10(spectrogram);
                }
                else if (log_mel == "dB")
                {
                    if (power == 1.0)
                    {
                        spectrogram = amplitude_to_db(spectrogram, reference, min_value, db_range);
                    }
                    else if (power == 2.0)
                    {
                        spectrogram = power_to_db(spectrogram, reference, min_value, db_range);
                    }
                    else
                    {
                        throw new ValueError($"Cannot use log_mel option '{log_mel}' with power {power}");
                    }
                }
                else
                {
                    throw new ValueError($"Unknown log_mel option: {log_mel}");
                }

                spectrogram = np.asarray(spectrogram, dtype);
            }

            return spectrogram;
        }

        /// <summary>
        /// Converts an amplitude spectrogram to the decibel scale. This computes `20 * log10(spectrogram / reference)`, using
        /// basic logarithm properties for numerical stability.
        /// 
        /// The motivation behind applying the log function on the (mel) spectrogram is that humans do not hear loudness on a
        /// linear scale.Generally to double the perceived volume of a sound we need to put 8 times as much energy into it.
        /// 
        /// This means that large variations in energy may not sound all that different if the sound is loud to begin with.
        /// 
        /// This compression operation makes the (mel) spectrogram features match more closely what humans actually hear.
        /// </summary>
        /// <param name="spectrogram"></param>
        /// <param name="reference"></param>
        /// <param name="min_value"></param>
        /// <param name="db_range"></param>
        /// <returns></returns>
        public static NDArray amplitude_to_db(NDArray spectrogram, float reference = 1.0f, double min_value = 1e-5, float? db_range = null)
        {
            if (reference <= 0.0)
            {
                throw new ValueError("reference must be greater than zero");
            }

            if (min_value <= 0.0)
            {
                throw new ValueError("min_value must be greater than zero");
            }

            reference = (float)Math.Max(min_value, reference);

            spectrogram = np.clip(spectrogram, a_min: min_value, a_max: null);
            spectrogram = 20.0f * (np.log10(spectrogram) - np.log10(reference));

            if (db_range is not null)
            {
                if (db_range <= 0.0)
                {
                    throw new ValueError("db_range must be greater than zero");
                }

                spectrogram = np.clip(spectrogram, a_min: spectrogram.max() - db_range, a_max: null);
            }

            return spectrogram;
        }

        /// <summary>
        /// Converts a power spectrogram to the decibel scale. This computes `10 * log10(spectrogram / reference)`, using basic
        /// logarithm properties for numerical stability.
        /// 
        /// The motivation behind applying the log function on the (mel) spectrogram is that humans do not hear loudness on a
        /// linear scale.Generally to double the perceived volume of a sound we need to put 8 times as much energy into it.
        /// 
        /// This means that large variations in energy may not sound all that different if the sound is loud to begin with.
        /// 
        /// This compression operation makes the (mel) spectrogram features match more closely what humans actually hear.
        /// 
        /// Based on the implementation of `librosa.power_to_db`.
        /// </summary>
        /// <param name="spectrogram"></param>
        /// <param name="reference"></param>
        /// <param name="min_value"></param>
        /// <param name="db_range"></param>
        /// <returns></returns>
        public static NDArray power_to_db(NDArray spectrogram, float reference = 1.0f, double min_value = 1e-10, float? db_range = null)
        {
            if (reference <= 0.0)
            {
                throw new ValueError("reference must be greater than zero");
            }

            if (min_value <= 0.0)
            {
                throw new ValueError("min_value must be greater than zero");
            }

            reference = (float)Math.Max(min_value, reference);

            spectrogram = np.clip(spectrogram, a_min: min_value, a_max: null);
            spectrogram = 10.0f * (np.log10(spectrogram) - np.log10(reference));

            if (db_range is not null)
            {
                if (db_range <= 0.0)
                {
                    throw new ValueError("db_range must be greater than zero");
                }

                spectrogram = np.clip(spectrogram, a_min: spectrogram.max() - db_range, a_max: null);
            }

            return spectrogram;
        }

        /// <summary>
        /// Returns an array containing the specified window. This window is intended to be used with `stft`.
        /// </summary>
        /// <param name="window_length"></param>
        /// <param name="name"></param>
        /// <param name="periodic"></param>
        /// <param name="frame_length"></param>
        /// <param name="center"></param>
        /// <returns></returns>
        public static NDArray window_function(int window_length, string name = "hann", bool periodic = true, int? frame_length = null, bool center = true)
        {
            var length = periodic ? window_length + 1 : window_length;

            NDArray window = null;

            if (name == "boxcar")
            {
                window = np.ones(length);
            }
            else if (ArrayHelper.GetArray("hamming", "hamming_window").Contains(name))
            {
                window = hanning(length); 
            }
            else if (ArrayHelper.GetArray("hann", "hann_window").Contains(name))
            {
                window = hanning(length); 
            }
            else if (name == "povey")
            {
                window = np.power(hanning(length), 0.85f); 
            }
            else
            {
                throw new ValueError($"Unknown window function '{name}'");
            }

            if(periodic)
            {
                window = window[":-1"];
            }

            if(frame_length is null)
            {
                return window;
            }

            if(window_length > frame_length)
            {
                throw new ValueError($"Length of the window ({window_length}) may not be larger than frame_length ({frame_length})");
            }

            var padded_window = np.zeros(frame_length.Value);
            var offset = center ? (int)Math.Floor((frame_length.Value - window_length) / 2.0) : 0;
            padded_window[offset..(offset + window_length)] = window;

            return padded_window;
        }

        /// <summary>
        /// Return the Hanning window.
        /// 
        /// The Hanning window is a taper formed by using a weighted cosine.
        /// </summary>
        /// <param name="M"></param>
        /// <returns></returns>
        public static NDArray hanning(int M)
        {
            // Ensures at least float64 via 0.0.  M should be an integer, but conversion
            // to double is safe for a range.
            var values = np.array([0.0f, M]);

            M = values[1].item<int>();

            if((M < 1))
            {
                return np.array(new int[] { }, dtype: values.dtype);
            }
            else if(M == 1)
            {
                return np.ones(1, dtype : values.dtype);
            }

            var n = np.arange(1 - M, M, 2);

            return 0.5 + 0.5 * np.cos(np.pi * n / (M - 1));
        }
    }
}
