using NumSharp;
using SharpUtility.Helper;
using TransformersSharp.feature_extraction_utils;
using TransformersSharp.Model;

namespace TransformersSharp.models.wav2vec2
{
    /// <summary>
    /// Constructs a Wav2Vec2 feature extractor.
    /// 
    /// This feature extractor inherits from [`~feature_extraction_sequence_utils.SequenceFeatureExtractor`] which contains
    /// most of the main methods. Users should refer to this superclass for more information regarding those methods.
    /// </summary>
    public class Wav2Vec2FeatureExtractor : SequenceFeatureExtractor
    {
        public override string[] model_input_names => ["input_values", "attention_mask"];
        public bool do_normalize { get; set; }

        public Wav2Vec2FeatureExtractor(int feature_size = 1, int sampling_rate = 16000, float padding_value = 0.0f, bool return_attention_mask = false, bool do_normalize = true, Dictionary<string, dynamic> kwargs = null) : base(feature_size, sampling_rate, padding_value, kwargs)
        {
            this.return_attention_mask = return_attention_mask;
            this.do_normalize = do_normalize;
        }

        /// <summary>
        /// Main method to featurize and prepare for the model one or several sequence(s).
        /// </summary>
        /// <param name="raw_speech"></param>
        /// <param name="padding"></param>
        /// <param name="max_length"></param>
        /// <param name="truncation"></param>
        /// <param name="pad_to_multiple_of"></param>
        /// <param name="return_attention_mask"></param>
        /// <param name="return_tensors"></param>
        /// <param name="sampling_rate"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public BatchFeature call(dynamic raw_speech, dynamic padding = null, long? max_length = null, bool truncation = false,
                                int? pad_to_multiple_of = null, bool? return_attention_mask = null, string return_tensors = null, int? sampling_rate = null,
                                Dictionary<string, dynamic> kwargs = null)
        {
            padding ??= false;

            if (sampling_rate is not null)
            {
                if (sampling_rate != this.sampling_rate)
                {
                    throw new ValueError($"The model corresponding to this feature extractor: {this.GetType().Name} was trained using a sampling rate of" +
                        $" {this.sampling_rate}. Please make sure that the provided `raw_speech` input was sampled with" +
                        $" {this.sampling_rate} and not {sampling_rate}.");
                }
            }
            else
            {
                LogHelper.LogWarnning($"It is strongly recommended to pass the `sampling_rate` argument to `{this.GetType().Name}()`. " +
                    "Failing to do so can result in silent errors that might be hard to debug.");
            }

            var is_batched_numpy = raw_speech is NDArray && raw_speech.shape.Length > 1;

            if (is_batched_numpy && raw_speech.shape.Length > 2)
            {
                throw new ValueError($"Only mono-channel audio is supported for input to {this.GetType().Name}");
            }

            var is_batched = is_batched_numpy
                || (ObjectHelper.IsListOrTuple(raw_speech) && (raw_speech[0] is NDArray || ObjectHelper.IsListOrTuple(raw_speech[0])));

            // always return batch
            if (!is_batched)
            {
                raw_speech = new List<dynamic>() { raw_speech };
            }

            // convert into correct format for padding
            var encoded_inputs = new BatchFeature(new Dictionary<string, dynamic>() { { "input_values", raw_speech } });

            BatchFeature padded_inputs = this.pad(
                               encoded_inputs,
                               padding: padding,
                               max_length: max_length,
                               truncation: truncation,
                               pad_to_multiple_of: pad_to_multiple_of,
                               return_attention_mask: return_attention_mask
                           );

            // convert input values to correct format
            var input_values = padded_inputs["input_values"];

            if (!(input_values[0] is NDArray))
            {
                padded_inputs["input_values"] = (input_values as List<dynamic>).Select(array => np.asarray(array, dtype: np.float32)).ToList();
            }
            else if (!(input_values is NDArray) && (input_values[0] is NDArray) && (input_values[0].dtype == np.dtype("float64")))
            {
                padded_inputs["input_values"] = (input_values as List<dynamic>).Select(array => array.astype(np.float32)).ToList();
            }
            else if (input_values is NDArray && input_values.dtype == np.dtype("float64"))
            {
                padded_inputs["input_values"] = input_values.astype(np.float32);
            }

            // convert attention_mask to correct format
            var attention_mask = padded_inputs.GetValueOrDefault("attention_mask");

            if (attention_mask is not null)
            {
                padded_inputs["attention_mask"] = (attention_mask as List<dynamic>).Select(array => np.asarray(array, dtype: np.int32)).ToList();
            }

            // zero-mean and unit-variance normalization
            if (this.do_normalize)
            {
                attention_mask = this._get_padding_strategies(padding, max_length = max_length) != PaddingStrategy.DO_NOT_PAD ? attention_mask : null;

                var values = padded_inputs["input_values"];

                padded_inputs["input_values"] = this.zero_mean_unit_var_norm(
                    ObjectHelper.IsList(values) ? values : new List<NDArray>() { values }
                    , attention_mask: attention_mask, padding_value: this.padding_value);
            }

            if (return_tensors is not null)
            {
                padded_inputs = padded_inputs.convert_to_tensors(return_tensors);
            }

            return padded_inputs;
        }

        /// <summary>
        ///  Every array in the list is normalized to have zero mean and unit variance
        /// </summary>
        /// <param name="input_values"></param>
        /// <param name="attention_mask"></param>
        /// <param name="padding_value"></param>
        /// <returns></returns>
        public List<NDArray> zero_mean_unit_var_norm(List<NDArray> input_values, List<NDArray> attention_mask, float? padding_value = 0.0f)
        {
            var normed_input_values = new List<NDArray>();

            if (attention_mask is not null)
            {
                for (var i = 0; i < attention_mask.Count; i++)
                {
                    attention_mask[i] = np.array(attention_mask[i]).astype(np.int32);
                }

                foreach (var (vector, length) in input_values.Zip(attention_mask.Select(item => item.sum(-1)), (v, l) => (v, l)))
                {
                    var normed_slice = (vector - vector[$":{length}"].mean()) / np.sqrt(vector[$":{length}"].var() + 1e-7);

                    if ((length < normed_slice.shape[0]).item<bool>() == true)
                    {
                        normed_slice[$":{length}"] = padding_value;
                    }

                    normed_input_values.Add(normed_slice);
                }
            }
            else
            {
                var array = input_values.Select(x => (x - x.mean()) / np.sqrt(x.var() + 1e-7)); 

                if(input_values.Count == 1)
                {
                    normed_input_values = new List<NDArray>() { array.FirstOrDefault().flatten() };
                }
                else
                {
                    normed_input_values = array.ToList();
                }               
            }

            return normed_input_values;
        }
    }
}
