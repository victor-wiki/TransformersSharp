using SharpUtility.Extension;
using TransformersSharp.feature_extraction_utils;
using TransformersSharp.Model;
using TransformersSharp.processing_utils;
using TransformersSharp.tokenization_utils;

namespace TransformersSharp.models.wav2vec2
{
    public class Wav2Vec2Processor : ProcessorMixin
    {
        /// <summary>
        /// The processor doesn't return text ids and the model seems to not need them
        /// </summary>
        public string[] model_input_names => Enumerable.Concat(this.feature_extractor.model_input_names as IEnumerable<string>, ["labels"]).ToArray();

        public Wav2Vec2Processor(FeatureExtractionMixin feature_extractor, PreTrainedTokenizer tokenizer, Dictionary<string, dynamic> kwargs) : base(args: new List<dynamic>() { feature_extractor, tokenizer }, kwargs: kwargs)
        {

        }

        /// <summary>
        /// This method returns the results of each `call` method. If both are used, the output is a dictionary containing the results of both.
        /// </summary>
        /// <param name="audio"></param>
        /// <param name="text"></param>
        /// <param name="kwargs"></param>
        public dynamic call(dynamic audio, dynamic text = null, Dictionary<string, dynamic> kwargs = null)
        {
            if (audio is null && text is null)
            {
                throw new ArgumentException("You need to specify either an `audio` or `text` input to process.");
            }

            var output_kwargs = this.merge_kwargs(new Wav2Vec2ProcessorKwargs(), tokenizer_init_kwargs: this.tokenizer.init_kwargs, kwargs: kwargs.clone());

            dynamic inputs = null;
            dynamic encodings = null;

            if (audio is not null)
            {
                inputs = this.doCall(this.feature_extractor, audio, output_kwargs["audio_kwargs"]);
            }

            if (text is not null)
            {
                encodings = this.doCall(this.tokenizer, text, output_kwargs["text_kwargs"]);
            }

            if (text is null)
            {
                return inputs;
            }
            else if (audio is null)
            {
                return encodings;
            }
            else
            {
                inputs["labels"] = encodings["input_ids"];

                return inputs;
            }
        }

        private dynamic doCall(object obj, object parameter, Dictionary<string, dynamic> kwargs = null)
        {
            var method = obj.GetType().GetMethod("call");
            var parameters = method.GetParameters().ToList();
            var callingParameters = new List<object>() { parameter };

            for (var i = 1; i < parameters.Count; i++)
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

            return method.Invoke(obj, callingParameters.ToArray());
        }

        /// <summary>
        /// This method operates on batches of extracted features and/or tokenized text. It forwards all arguments to
        /// [`Wav2Vec2FeatureExtractor.pad`] and/or [`PreTrainedTokenizer.pad`] depending on the input modality and returns their outputs. If both modalities are passed, [`Wav2Vec2FeatureExtractor.pad`] and [`PreTrainedTokenizer.pad`] are called.
        /// </summary>
        /// <param name="ars"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public dynamic pad(List<dynamic> args, Dictionary<string, dynamic> kwargs)
        {
            var input_features = kwargs.pop("input_features", null);
            var labels = kwargs.pop("labels", null);

            if (args.Count > 0)
            {
                input_features = args[0];
                args = args.Skip(1).ToList();
            }

            if (input_features is not null)
            {
                input_features = this.feature_extractor.pad(input_features, args, kwargs);
            }

            if (labels is not null)
            {
                labels = this.tokenizer.pad(labels, kwargs);
            }

            if (labels is null)
            {
                return input_features;
            }
            else if (input_features is null)
            {
                return labels;
            }
            else
            {
                input_features["labels"] = labels["input_ids"];

                return input_features;
            }
        }
    }
}
