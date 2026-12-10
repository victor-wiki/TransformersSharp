using TransformersSharp.configuration_utils;

namespace TransformersSharp.cache_utils
{
    /// <summary>
    /// Static Cache class to be used with `torch.compile(model)` and `torch.export()`. It will check the `config`
    /// for potential hybrid cache structure, and initialize each layer accordingly.
    /// 
    /// See `Cache` for details on common methods that are implemented by all cache classes.
    /// </summary>
    public class StaticCache : Cache
    {
        // Pass-in kwargs as well to avoid crashing for BC (it used more arguments before)
        public StaticCache(PreTrainedConfig config, long max_cache_len, bool offloading = false, bool offload_only_non_sliding = true, Dictionary<string, dynamic> kwargs = null)
        {
            var (layer_types, layer_kwargs) = cache_utils.Utils.get_layer_types_and_kwargs(config.get_text_config(decoder: true));

            layer_kwargs["max_cache_len"] = max_cache_len;

            // Dispatch the layer types
            layers ??= new List<dynamic>();
            
            foreach(var layer_type in layer_types)
            {
                Type type = cache_utils.Utils.STATIC_LAYER_TYPE_MAPPING[layer_type];

                var parameters = type.GetConstructors().FirstOrDefault(item => item.GetParameters().Length > 0).GetParameters();
                var callingPrameters = new List<object>();

                foreach(var parameter in parameters)
                {
                    string name = parameter.Name;

                    if(layer_kwargs.ContainsKey(name))
                    {
                        callingPrameters.Add(layer_kwargs[name]);
                    }
                    else
                    {
                        callingPrameters.Add(parameter.DefaultValue ?? null);
                    }
                }


                var instance = Activator.CreateInstance(type, callingPrameters.ToArray());

                this.layers.Add(instance);
            }

            this.Init(layers, layer_class_to_replicate, offloading, offload_only_non_sliding);
        }
    }
}
