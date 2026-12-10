using System;
using System.Collections.Generic;
using System.Text;
using TransformersSharp.generation.configuration_utils;

namespace TransformersSharp.generation.continuous_batching
{
    public class ContinuousBatchingManager
    {
        public ProtoPretrainedModel model { get; set; }

        public ContinuousBatchingManager(ProtoPretrainedModel model, GenerationConfig generation_config, ContinuousBatchingConfig continuous_batching_config, WorkloadHints workload_hints = null)
        {
            ////to do
        }
    }
}
