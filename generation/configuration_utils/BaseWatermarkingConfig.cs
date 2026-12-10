using Newtonsoft.Json;
using SharpUtility.Extension;
using SharpUtility.Helper;
using TransformersSharp.Extension;
using TransformersSharp.generation.logits_process;

namespace TransformersSharp.generation.configuration_utils
{
    /// <summary>
    /// Generic watermarking config
    /// </summary>
    public abstract class BaseWatermarkingConfig
    {
        /// <summary>
        /// Constructs a BaseWatermarkingConfig instance from a dictionary of parameters.
        /// </summary>
        /// <param name="config_dict"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public static dynamic from_dict(Dictionary<string, dynamic> config_dict, Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            Type cls = kwargs.pop("cls", typeof(BaseWatermarkingConfig));

            var config = TypeHelper.CreateInstance(cls, config_dict);

            var to_remove = new List<string>();

            foreach (var item in kwargs)
            {
                var key = item.Key;
                var value = item.Value;

                if (config.hasattr(key))
                {
                    config.setattr(key, value);
                }

                to_remove.Add(key);
            }

            foreach (var key in to_remove)
            {
                kwargs.pop(key, null);
            }

            return config;
        }

        public Dictionary<string, dynamic> to_dict()
        {
            return JsonConvert.DeserializeObject<Dictionary<string, dynamic>>(this.to_json_string());
        }

        public string to_json_string()
        {
            return JsonConvert.SerializeObject(this);
        }

        public void update(Dictionary<string, dynamic> kwargs)
        {
            foreach (var item in kwargs)
            {
                string key = item.Key;
                object value = item.Value;

                if (this.hasattr(key))
                {
                    this.setattr(key, value);
                }
            }
        }

        public abstract void validate();
        public abstract WatermarkLogitsProcessor construct_processor(int vocab_size, string device);
    }
}
