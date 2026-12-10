using NumSharp;
using SharpUtility.Extension;
using SharpUtility.Helper;
using TransformersSharp.Helper;
using TransformersSharp.Model;
using TransformersSharp.utils;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.feature_extraction_utils
{
    public class SequenceFeatureExtractor : FeatureExtractionMixin
    {
        public virtual string[] model_input_names => [];

        public int feature_size { get; set; }
        public int sampling_rate { get; set; }
        public float? padding_value { get; set; }
        public string padding_side { get; set; }
        public bool return_attention_mask { get; set; }

        public SequenceFeatureExtractor(int feature_size, int sampling_rate, float padding_value, Dictionary<string, dynamic> kwargs) : base(kwargs)
        {
            this.feature_size = feature_size;
            this.sampling_rate = sampling_rate;
            this.padding_value = padding_value;

            this.padding_side = kwargs.pop("padding_side", "right");
            this.return_attention_mask = kwargs.pop("return_attention_mask", true);
        }

        /// <summary>
        /// Pad input values / input vectors or a batch of input values / input vectors up to predefined length or to the
        /// max sequence length in the batch.
        /// 
        /// Padding side (left/right) padding values are defined at the feature extractor level (with `this.padding_side`,
        /// `this.padding_value`)
        /// </summary>
        /// <param name="processed_features"></param>
        /// <param name="padding"></param>
        /// <param name="max_length"></param>
        /// <param name="truncation"></param>
        /// <param name="pad_to_multiple_of"></param>
        /// <param name="return_attention_mask"></param>
        /// <param name="return_tensors"></param>
        /// <returns></returns>
        public BatchFeature pad(dynamic processed_features, dynamic padding = null, long? max_length = null, bool truncation = false,
                                int? pad_to_multiple_of = null,
                                bool? return_attention_mask = null,
                                string return_tensors = null)
        {
            padding ??= true;

            // If we have a list of dicts, let's convert it in a dict of lists
            // We do this to allow using this method as a collate_fn function in PyTorch Dataloader
            if (ObjectHelper.IsListOrTuple(processed_features) && (ObjectHelper.IsDictionary(processed_features[0]) || processed_features[0] is BatchFeature))
            {
                // Call .keys() explicitly for compatibility with TensorDict and other Mapping subclasses
                processed_features = (processed_features[0].Keys as IEnumerable<string>).ToDictionary(key => key, key => (processed_features as List<dynamic>).Select(example => example[key]).ToList());
            }

            // The model's main input name, usually `input_values`, has be passed for padding
            if (!processed_features.ContainsKey(this.model_input_names[0]))
            {
                throw new ValueError("You should supply an instance of `transformers.BatchFeature` or list of `transformers.BatchFeature`" +
                    $" to this method that includes {this.model_input_names[0]}, but you provided" +
                    $" {(processed_features[0].Keys as IEnumerable<string>).ToFridenlyString()}");

            }

            var required_input = processed_features[this.model_input_names[0]];
            return_attention_mask = return_attention_mask is not null ? return_attention_mask : this.return_attention_mask;

            if (required_input.Count == 0)
            {
                if (return_attention_mask == true)
                {
                    processed_features["attention_mask"] = new List<dynamic>();

                    return processed_features;
                }
            }

            // If we have PyTorch tensors or lists as inputs, we cast them as Numpy arrays
            // and rebuild them afterwards if no return_tensors is specified
            // Note that we lose the specific device the tensor may be on for PyTorch

            var first_element = required_input[0];

            if (ObjectHelper.IsListOrTuple(first_element))
            {
                // first_element might be an empty list/tuple in some edge cases so we grab the first non empty element.
                var index = 0;

                if (required_input[index].Count == 0)
                {
                    index += 1;
                }

                if (index < required_input.Count)
                {
                    first_element = required_input[index][0];
                }
            }

            if (return_tensors is null)
            {
                if (generic.is_torch_tensor(first_element))
                {
                    return_tensors = "pt";
                }
                else if (first_element is int or float or NDArray || ObjectHelper.IsListOrTuple(first_element))
                {
                    return_tensors = "np";
                }
                else
                {
                    throw new ValueError($"type of {first_element} unknown: {first_element.GetType().Name}. " +
                        "Should be one of a python, numpy, or pytorch object.");
                }
            }

            foreach (var (key, value) in processed_features as Dictionary<string, dynamic>)
            {
                if (value[0] is int or float)
                {
                    processed_features[key] = generic.to_numpy(value);
                }
                else if (!(value is NDArray))
                {
                    // An already-batched numpy array can be used as-is; splitting it
                    // into a list of per-example arrays is pure overhead and is very
                    // slow for large inputs (e.g. long audio).
                    processed_features[key] = (value as IEnumerable<dynamic>).Select(v => generic.to_numpy(v)).ToList();
                }
            }

            // Convert padding_strategy in PaddingStrategy
            var padding_strategy = this._get_padding_strategies(padding: padding, max_length: max_length);

            required_input = processed_features[this.model_input_names[0]];

            int batch_size = required_input.Count;

            if (!((processed_features as Dictionary<string, dynamic>).Values).Any(v => v.Count == batch_size))
            {
                throw new ValueError("Some items in the output dictionary have a different batch size than others.");
            }

            var truncated_inputs = new List<Dictionary<string, dynamic>>();

            foreach (var i in RangeHelper.GetRange(batch_size))
            {
                var inputs = (processed_features as Dictionary<string, dynamic>).ToDictionary(item => item.Key, item => item.Value[i]);

                // truncation
                var inputs_slice = this._truncate(inputs,
                                        max_length: max_length,
                                        pad_to_multiple_of: pad_to_multiple_of,
                                        truncation: truncation
                                    );

                truncated_inputs.Add(inputs_slice);
            }

            if (padding_strategy == PaddingStrategy.LONGEST)
            {
                // make sure that `max_length` cannot be longer than the longest truncated length
                max_length = truncated_inputs.Select(input_slice => LengthHelper.GetNDArrayLength(input_slice[this.model_input_names[0]])).Max();

                padding_strategy = PaddingStrategy.MAX_LENGTH;
            }

            var batch_outputs = new Dictionary<string, dynamic>();

            foreach (var i in RangeHelper.GetRange(batch_size))
            {
                // padding
                Dictionary<string, dynamic> outputs = this._pad(truncated_inputs[i],
                                        max_length: max_length,
                                        padding_strategy: padding_strategy,
                                        pad_to_multiple_of: pad_to_multiple_of,
                                        return_attention_mask: return_attention_mask
                                       );

                foreach (var (key, value) in outputs)
                {
                    if (!batch_outputs.ContainsKey(key))
                    {
                        batch_outputs[key] = new List<dynamic>();
                    }

                    dynamic v = value;

                    if (value.dtype == np.dtype("float64"))
                    {
                        v = value.astype(np.float32);
                    }

                    batch_outputs[key].Add(v);
                }
            }

            return new BatchFeature(batch_outputs, tensor_type: return_tensors);
        }

        /// <summary>
        /// Pad inputs (on left/right and up to predefined length or max length in the batch)
        /// </summary>
        /// <param name="processed_features"></param>
        /// <param name="max_length"></param>
        /// <param name="pad_to_multiple_of"></param>
        /// <param name="return_attention_mask"></param>
        /// <returns></returns>
        private Dictionary<string, dynamic> _pad(Dictionary<string, dynamic> processed_features, long? max_length = null, string padding_strategy = null, int? pad_to_multiple_of = null, bool? return_attention_mask = null)
        {
            var required_input = processed_features[this.model_input_names[0]];

            var length = LengthHelper.GetNDArrayLength(required_input);

            if (padding_strategy == PaddingStrategy.LONGEST)
            {
                max_length = length;
            }

            var needs_to_be_padded = padding_strategy != PaddingStrategy.DO_NOT_PAD && length < max_length;

            if (max_length is not null && pad_to_multiple_of is not null && (max_length.Value % pad_to_multiple_of.Value != 0))
            {
                max_length = (long)(Math.Floor(max_length.Value * 1.0 / pad_to_multiple_of.Value) + 1) * pad_to_multiple_of;
            }

            if (return_attention_mask == true && !processed_features.ContainsKey("attention_mask"))
            {
                processed_features["attention_mask"] = np.ones(length, dtype: np.int32);
            }

            NDArray nd = null;

            if (needs_to_be_padded)
            {
                var difference = max_length - length;

                if (this.padding_side == "right")
                {
                    if (return_attention_mask == true)
                    {
                        processed_features["attention_mask"] = np.pad(processed_features["attention_mask"], new int[] { 0, (int)difference });
                    }

                    if (this.feature_size > 1)
                    {
                        nd = np.pad(required_input, new int[,] { { 0, (int)difference }, { 0, 0 } }, "constant", constant_values: this.padding_value);
                    }
                    else
                    {
                        nd = np.pad(required_input, new int[] { 0, (int)difference }, "constant", constant_values: this.padding_value);
                    }

                    processed_features[this.model_input_names[0]] = nd;
                }
                else if (this.padding_side == "left")
                {
                    if (return_attention_mask == true)
                    {
                        processed_features["attention_mask"] = np.pad(processed_features["attention_mask"], new int[] { (int)difference, 0 });

                        if (this.feature_size > 1)
                        {
                            nd = np.pad(required_input, new int[,] { { (int)difference, 0 }, { 0, 0 } }, "constant", constant_values: this.padding_value);
                        }
                        else
                        {
                            nd = np.pad(required_input, new int[] { (int)difference, 0 }, "constant", constant_values: this.padding_value);
                        }

                        processed_features[this.model_input_names[0]] = nd;
                    }
                }
                else
                {
                    throw new ValueError($"Invalid padding strategy:{this.padding_side}");
                }
            }

            return processed_features;
        }

        /// <summary>
        /// Truncate inputs to predefined length or max length in the batch
        /// </summary>
        /// <param name="processed_features"></param>
        /// <param name="max_length"></param>
        /// <param name="pad_to_multiple_of"></param>
        /// <param name="truncation"></param>
        /// <returns></returns>
        private Dictionary<string, dynamic> _truncate(Dictionary<string, dynamic> processed_features, long? max_length = null, int? pad_to_multiple_of = null, bool? truncation = null)
        {
            if (truncation != true)
            {
                return processed_features;
            }
            else if (truncation == true && max_length is null)
            {
                throw new ValueError("When setting ``truncation=True``, make sure that ``max_length`` is defined.");
            }

            var required_input = processed_features[this.model_input_names[0]];

            // find `max_length` that fits `pad_to_multiple_of`
            if (max_length is not null && pad_to_multiple_of is not null && (max_length % pad_to_multiple_of != 0))
            {
                max_length = ((int)(Math.Floor(max_length.Value * 1.0 / pad_to_multiple_of.Value)) + 1) * pad_to_multiple_of.Value;
            }

            var needs_to_be_truncated = LengthHelper.GetLength(required_input) > max_length;

            if (needs_to_be_truncated)
            {
                processed_features[this.model_input_names[0]] = processed_features[this.model_input_names[0]].Skip(max_length).ToList();

                if (processed_features.ContainsKey("attention_mask"))
                {
                    processed_features["attention_mask"] = processed_features["attention_mask"].Skip(max_length).ToList();
                }
            }

            return processed_features;
        }

        /// <summary>
        /// Find the correct padding strategy
        /// </summary>
        /// <param name="padding"></param>
        /// <param name="max_length"></param>
        /// <returns></returns>
        protected string _get_padding_strategies(dynamic padding = null, long? max_length = null)
        {
            padding ??= false;
            string strPadding = padding?.ToString()?.ToLower();

            string padding_strategy = null;

            // Get padding strategy
            if (strPadding != "false")
            {
                if (strPadding == "true")
                {
                    padding_strategy = PaddingStrategy.LONGEST;  // Default to pad to the longest sequence in the batch
                }
                else if (padding is string str)
                {
                    padding_strategy = str;
                }
            }
            else
            {
                padding_strategy = PaddingStrategy.DO_NOT_PAD;
            }

            // Set max length if needed
            if (max_length is null)
            {
                if (padding_strategy == PaddingStrategy.MAX_LENGTH)
                {
                    throw new ValueError($"When setting ``padding={PaddingStrategy.MAX_LENGTH}``, make sure that max_length is defined");
                }
            }

            // Test if we have a padding value
            if (padding_strategy != PaddingStrategy.DO_NOT_PAD && (this.padding_value is null))
            {
                throw new ValueError("Asking to pad but the feature_extractor does not have a padding value. Please select a value to use" +
                    " as `padding_value`. For example: `feature_extractor.padding_value = 0.0`.");
            }

            return padding_strategy;
        }
    }
}
