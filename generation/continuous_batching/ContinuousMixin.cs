using PyException.common;
using SharpUtility.Helper;
using System;
using System.Collections.Generic;
using System.Text;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.Extension;
using TransformersSharp.generation.configuration_utils;
using static Tensorboard.CostGraphDef.Types;
using static TorchSharp.torch;

namespace TransformersSharp.generation.continuous_batching
{
    /// <summary>
    /// Mixin class for models to add continuous batching capabilities. Continuous batching has three entry points:
    /// - `init_continuous_batching`, which is the actual entry point for continuous batching
    /// - `continuous_batching_context_manager`, which itself is a wrapper around `init_continuous_batching`
    /// - `generate_batch`, which is really a wrapper around `continuous_batching_context_manager`
    /// </summary>
    public class ContinuousMixin
    {
        public GenerationConfig generation_config { get; set; }

        public dynamic init_continuous_batching(GenerationConfig generation_config=null, ContinuousBatchingConfig continuous_batching_config=null, WorkloadHints workload_hints =null)
        {
            using (torch.no_grad())
            {
                // Mandatory attributes
                if (!this.hasattr("config") || !this.hasattr("device") || !this.hasattr("dtype"))
                {
                    throw new AttributeError("Model must have 'config', 'device', and 'dtype' attributes.");
                }

                // If a persistent manager is found we return it
                var cached_manager = this.getattr<dynamic>("_cached_continuous_batching_manager", null);

                if (cached_manager is ContinuousBatchingManager)
                {
                    LogHelper.LogInfo("Cached continuous batching manager found: it will be re-used instead of creating a new one. If you" +
                        " want to create a new manager, you should call `destroy_cached_continuous_batching_manager` first.");

                    //cached_manager.switch_to_cb_friendly_attn(this);  // might have switched in .stop ////to do
                    return cached_manager;
                }

                // Retrieve generation config
                var gen_config = generation_config is not null ? generation_config : this.generation_config;

                if (gen_config is null)
                {
                    throw new ValueError("A GenerationConfig must be provided or set in the model.");
                }

                // Warn about EOS
                if (gen_config.eos_token_id is null)
                {
                    LogHelper.LogInfo("`eos_token_id` not set in GenerationConfig. Setting to -1 (disabled).");
                    gen_config.eos_token_id = -1;
                }

                // Retrieve continuous batching config, or create it if none is provided
                if (continuous_batching_config is null)
                {
                    if (gen_config.getattr<dynamic>("continuous_batching_config", null) is ContinuousBatchingConfig)
                    {
                        LogHelper.LogWarnning("Passing ContinuousBatchingConfig through GenerationConfig is deprecated. Please pass it separately" +
                            " using the continuous_batching_config kwarg.");

                        continuous_batching_config = gen_config.getattr<ContinuousBatchingConfig>("continuous_batching_config");
                    }
                    else
                    {
                        continuous_batching_config = new ContinuousBatchingConfig();
                    }
                }

                // Create and return the manager
                return new ContinuousBatchingManager(
                    model: null, //this, ////to do
                    generation_config: gen_config,
                    continuous_batching_config: continuous_batching_config,
                    workload_hints: workload_hints
                );
            }
        }
    }
}
