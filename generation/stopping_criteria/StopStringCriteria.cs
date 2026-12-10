using SharpUtility.Extension;
using SharpUtility.Helper;
using System.Text;
using TorchSharp;
using TransformersSharp.Extension;
using TransformersSharp.tokenization_utils;

namespace TransformersSharp.generation.stopping_criteria
{
    /// <summary>
    /// This class can be used to stop generation whenever specific string sequences are generated. It preprocesses
    /// the strings together with the tokenizer vocab to find positions where tokens can validly complete the stop strings.
    /// </summary>
    public class StopStringCriteria: StoppingCriteria
    {
        private string _stop_string_matching_mode;
        private dynamic _stop_strings_for_matching;

        public List<string> stop_strings { get; set; }

        public StopStringCriteria(PreTrainedTokenizerBase tokenizer, dynamic stop_strings)
        {
            if(stop_strings is string str)
            {
                stop_strings = new List<string>() { str };
            }

            this.stop_strings = stop_strings;
            this._stop_string_matching_mode = this._get_stop_string_matching_mode(tokenizer);
            this._stop_strings_for_matching = this._get_stop_strings_for_matching(
                this.stop_strings, this._stop_string_matching_mode
            );
        }

        private dynamic _get_stop_strings_for_matching(List<string> stop_strings, string matching_mode)
        {
            if(matching_mode is null)
            {
                return stop_strings;
            }

            return stop_strings.Select(stop_string => Encoding.UTF8.GetBytes(stop_string)).ToList();
        }

        private string _get_stop_string_matching_mode(PreTrainedTokenizerBase tokenizer)
        {
            var decoder = tokenizer.getattr<PreTrainedTokenizerBase>("backend_tokenizer", null).getattr<dynamic>("decoder", null);

            if(decoder is null)
            {
                return null;
            }

            var decoder_state = decoder.getattr("__getstate__", lambda: null)(); ////to do

            if(decoder_state is string)
            {
                decoder_state = decoder_state.encode();
            }

            dynamic decoder_config = null;

            if(decoder_state is byte[] bytes)
            {
                decoder_config = JsonHelper.DeserializeObject(Encoding.UTF8.GetString(bytes));
            }

            // Some decoders do not expose a JSON state.
            if(decoder.GetName() == "ByteLevel")
            {
                return "byte_level";
            }

            if (decoder_config is not null)
            {
                // Prefer explicit "<0xNN>" byte-fallback tokens if both markers appear.
                if(_decoder_has_type(decoder_config, "ByteFallback"))
                {
                    return "byte_fallback";
                }
                else if(_decoder_has_type(decoder_config, "ByteLevel"))
                {
                    return "byte_level";
                }
            }

            return null;
        }

        private static bool _decoder_has_type(dynamic decoder_config, string decoder_type)
        {
            if(ObjectHelper.IsDictionary(decoder_config))
            {
                var dict = decoder_config as Dictionary<string, dynamic>;

                if (dict.get<string>("type") == decoder_type)
                {
                    return true;
                }

                return dict.Values.Any(value => _decoder_has_type(value, decoder_type));
            }   
            else if(ObjectHelper.IsList(decoder_config))
            {
                return (decoder_config as List<dynamic>).Any(value => _decoder_has_type(value, decoder_type));
            }

            return false;
        }

        public override torch.Tensor call(torch.Tensor input_ids, List<torch.Tensor> scores, int new_token_length = 1, Dictionary<string, dynamic> kwargs = null)
        {
            throw new NotImplementedException();
        }
    }
}
