using SharpUtility.Helper;
using System;
using System.Collections.Generic;
using System.Text;
using TransformersSharp.configuration_utils;
using TransformersSharp.Extension;
using static Tensorboard.CostGraphDef.Types;

namespace TransformersSharp.cache_utils
{
    public class Utils
    {
        // Mappings from layer_type to layer cache class
        public static readonly Dictionary<string, Type> DYNAMIC_LAYER_TYPE_MAPPING = new Dictionary<string, Type>()
       {
            { "full_attention", typeof(DynamicLayer) },
            // From a cache point of view, sliding and chunked are the same in how they should behave, only the mask differs
            {"sliding_attention", typeof(DynamicSlidingWindowLayer) },
            {"chunked_attention", typeof(DynamicSlidingWindowLayer) },
            // Linear-attention-shaped placeholders (no per-token KV; recurrent state only).
            // "conv" reuses the same cache shape as linear attention but stores a conv state buffer rather than recurrent SSM state
            { "conv", typeof(LinearAttentionLayer) },
            { "linear_attention", typeof(LinearAttentionLayer)},
            // Hybrid layers carry both a linear-attention state and a dynamic-attention state.
            { "hybrid", typeof(LinearAttentionAndFullAttentionLayer) },
            {"hybrid_sliding", typeof(LinearAttentionAndSlidingWindowAttentionLayer) },
            // More exotic implementations
            { "deepseek_sparse_attention", typeof(DynamicIndexedLayer) },
            { "qwen_sparse_attention", typeof(DynamicIndexedLayer) },
            // Note: we want `moe` and `mlp` layers to be LinearAttentionLayer, so that we can correctly grab sequence length etc from
            // attention layers. Since they will stay empty (they don't need any cache), we don't want them to collide for mask creation etc
            // TODO: maybe use a dummy layer in those cases, or a dictionary {idx: Layer} for this.layers, so that we can skipthe indices
            // we don't need
            { "moe", typeof(LinearAttentionLayer) },
            { "mlp", typeof(LinearAttentionLayer) }
        };

        // Same but for StaticCache
        public static readonly Dictionary<string, Type> STATIC_LAYER_TYPE_MAPPING = new Dictionary<string, Type>()
        {
            { "full_attention", typeof(StaticLayer) },
            // From a cache point of view, sliding and chunked are the same in how they should behave, only the mask differs
            { "sliding_attention", typeof(StaticSlidingWindowLayer) },
            { "chunked_attention", typeof(StaticSlidingWindowLayer) },
            // LinearAttention layers are considered both static and dynamic (they are static, but are used as-is for any cache type)
            { "conv", typeof(LinearAttentionLayer) },
            { "linear_attention", typeof(LinearAttentionLayer) },
            // Hybrid layers carry both a linear-attention state and a dynamic-attention state.
            { "hybrid", typeof(LinearAttentionAndStaticFullAttentionLayer) },
            { "hybrid_sliding",typeof(LinearAttentionAndStaticSlidingWindowAttentionLayer) },
            // More exotic implementations
            { "deepseek_sparse_attention", typeof(StaticIndexedLayer) },
            { "qwen_sparse_attention", typeof(StaticIndexedLayer) },
            // Note: we want `moe` and `mlp` layers to be LinearAttentionLayer, so that we can correctly grab sequence length etc from
            // attention layers. Since they will stay empty (they don't need any cache), we don't want them to collide for mask creation etc
            // TODO: maybe use a dummy layer in those cases, or a dictionary {idx: Layer} for this.layers, so that we can skipthe indices
            // we don't need
            { "moe", typeof(LinearAttentionLayer) },
            { "mlp", typeof(LinearAttentionLayer) }
        };

        /// <summary>
        /// From a `config`, extract the layer types if not present already, as well as the kwargs needed to initialize
        /// the corresponding layer caches.
        /// </summary>
        /// <param name="config"></param>
        /// <returns></returns>
        public static (List<string>, Dictionary<string, dynamic>) get_layer_types_and_kwargs(PreTrainedConfig config)
        {
            var layer_types = config.getattr<List<string>>("layer_types", null);

            // If `layer_types` is not explicitly provided, infer it from config fields
            if (layer_types is null)
            {
                if (config.getattr<dynamic>("sliding_window", null) is not null)
                {
                    layer_types = RangeHelper.GetRange(config.num_hidden_layers).Select(item => "sliding_attention").ToList();
                }
                else if (config.getattr<dynamic>("attention_chunk_size", null) is not null)
                {
                    layer_types = RangeHelper.GetRange(config.num_hidden_layers).Select(item => "chunked_attention").ToList();
                }
                else
                {
                    layer_types = RangeHelper.GetRange(config.num_hidden_layers).Select(item => "full_attention").ToList();
                }
            }

            // Some models have shared layers thus no cache is needed for them (e.g. Gemma3n)
            var num_kv_shared_layers = config.getattr<int?>("num_kv_shared_layers", null);

            if (num_kv_shared_layers is not null && num_kv_shared_layers > 0)
            {
                layer_types = layer_types.SkipLast(num_kv_shared_layers.Value).ToList();
            }

            // Prepare additional kwargs that may be needed to __init__ the cache layers
            var layer_kwargs = new Dictionary<string, dynamic>();

            if (layer_types.Contains("sliding_attention") || layer_types.Contains("hybrid_sliding"))
            {
                layer_kwargs["sliding_window"] = config.getattr<dynamic>("sliding_window");
            }

            if (layer_types.Contains("chunked_attention"))
            {
                layer_kwargs["sliding_window"] = config.getattr<int?>("attention_chunk_size");
            }

            // In this case, we need to pass the config as well to properly __init__ the layer classes
            if (layer_types.Contains("heavily_compressed_attention") || layer_types.Contains("compressed_sparse_attention"))
            {
                layer_kwargs["config"] = config;
            }

            // We may need more than 1 conv/recurrent state
            if (layer_types.Any(layer_type => ArrayHelper.GetArray("conv", "linear_attention", "hybrid", "hybrid_sliding").Contains(layer_type)))
            {
                layer_kwargs["number_of_states"] = config.getattr<int>("number_of_conv_states", 1);
            }

            return (layer_types, layer_kwargs);
        }
    }
}
