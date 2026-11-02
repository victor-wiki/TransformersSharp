using SharpUtility.Extension;

namespace TransformersSharp.quantization_config
{
    public class QuantizationConfigMixin
    {
        public string backend { get; set; }
        public string quant_method { get; set; }
        public bool dequantize { get; set; }

        /// <summary>
        /// Instantiates a [`QuantizationConfigMixin`] from a Python dictionary of parameters.
        /// </summary>
        /// <param name="cls"></param>
        /// <param name="config_dict"></param>
        /// <param name="return_unused_kwargs"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public static dynamic from_dict(dynamic cls, Dictionary<string,dynamic> config_dict, bool return_unused_kwargs= false, Dictionary<string,dynamic> kwargs = null)
        {
            dynamic config =cls(config_dict); ////to do

            var to_remove = new List<string>();

            foreach(var (key,value) in kwargs)
            {
                if(config.hasattr(key))
                {
                    config.setattr(key, value);
                    to_remove.Add(key);
                }
            }
           
            foreach(var key in to_remove)
            {
                kwargs.pop(key, null);
            }

            return (config, return_unused_kwargs ? kwargs : null);
        }

        public Dictionary<string,string> get_loading_attributes()
        {
            var loading_attributes_dict = new Dictionary<string, string>() { { "backend", this.backend } };

            return loading_attributes_dict;
        }
    }
}
