using SharpUtility.Helper;
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;
using TorchSharp;
using TransformersSharp.configuration_utils;
using TransformersSharp.Helper;
using TransformersSharp.tokenization;
using static Tensorboard.CostGraphDef.Types;
using static TorchSharp.torch;

namespace TransformersSharp.cache_utils
{
    /// <summary>
    /// A cache that grows dynamically as more tokens are generated. This is the default for generative models.
    /// It stores the key and value states as a list of `CacheLayer`, one for each layer.The expected shape for each tensor
    /// in the `CacheLayer`s is `[batch_size, num_heads, seq_len, head_dim]`.
    /// If a config is passed, it will additionally check for sliding or hybrid cache structure, greatly reducing the
    /// memory requirement of the cached tensors to `[batch_size, num_heads, min(seq_len, sliding_window), head_dim]`.
    /// </summary>
    public class DynamicCache : Cache
    {
        public DynamicCache(List<torch.Tensor> ddp_cache_data = null, PreTrainedConfig config = null, bool offloading = false, bool offload_only_non_sliding = false)
        {
            var layers = new List<dynamic>();

            // If a config is passed, use it to infer the layer types and initialize accordingly
            if (config is not null)
            {
                var decoder_config = config.get_text_config(decoder: true);
                var (layer_types, layer_kwargs) = cache_utils.Utils.get_layer_types_and_kwargs(decoder_config);

                // Dispatch the layer types
                layers = new List<dynamic>();

                foreach (var layer_type in layer_types)
                {
                    Type type = cache_utils.Utils.DYNAMIC_LAYER_TYPE_MAPPING[layer_type];

                    var parameters = type.GetConstructors().FirstOrDefault().GetParameters();

                    var callingParameters = new List<object>();

                    for (var i = 0; i < parameters.Length; i++)
                    {
                        var p = parameters[i];
                        string name = p.Name;

                        if (layer_kwargs != null && layer_kwargs.ContainsKey(name))
                        {
                            callingParameters.Add(layer_kwargs[name]);
                        }
                        else
                        {
                            callingParameters.Add(p.DefaultValue ?? null);
                        }
                    }

                    layers.Add(Activator.CreateInstance(type, callingParameters.ToArray()));
                }
            }

            // In this case, use the passed data to already fill in the Cache
            if (ddp_cache_data is not null)
            {
                // Init all the layers with the data
                var layer_idx = 0;

                foreach (var kv_and_optional_sliding in ddp_cache_data)
                {
                    // kv_and_optional_sliding contains at least two elements: the key and value states. It can also
                    // contain a third element, which is an optional sliding window tensor.
                    var key_states = kv_and_optional_sliding[0];
                    var value_states = kv_and_optional_sliding[1];
                    var sliding_window_tensor = kv_and_optional_sliding.size(0) == 3 ? kv_and_optional_sliding[2] : null;

                    // If the config was not passed above, initialize a new cache layer for each entry of the ddp_data
                    if(config is null)
                    {
                        // If there is a sliding window tensor, use it to initialize the layer
                        if(sliding_window_tensor is not null)
                        {
                            layers.Add(new DynamicSlidingWindowLayer(sliding_window: sliding_window_tensor.item<int>()));
                        }
                        else
                        {
                            layers.Add(new DynamicLayer());
                        }
                    }

                    // Update the layer with the data if any
                    if(key_states is not null && value_states is not null)
                    {
                        layers[layer_idx].update(key_states, value_states);
                    }

                    layer_idx++;
                }
            }

            // If neither of config nor ddp_data was passed, then simply lazy init a full cache of DynamicLayer
            if(layers.Count == 0)
            {
                base.Init(layer_class_to_replicate: typeof(DynamicLayer), offloading: offloading, offload_only_non_sliding: offload_only_non_sliding);
            }
            else
            {
                base.Init(layers: layers, offloading: offloading, offload_only_non_sliding: offload_only_non_sliding);
            }
        }
    
        public IEnumerable<(dynamic, dynamic, torch.Tensor)> iter()
        {
            foreach(var layer in this.layers)
            {
                yield return (layer.keys, layer.values, layer.getattr<torch.Tensor>("_sliding_window_tensor", null));
            }
        }
    }
}
