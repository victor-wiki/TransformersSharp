using System;
using System.Collections.Generic;
using System.Text;
using TorchSharp;
using TransformersSharp.cache_utils;
using static Tensorboard.CostGraphDef.Types;

namespace TransformersSharp.modeling_outputs
{
    /// <summary>
    /// Base class for model's outputs that may also contain a past key/values (to speed up sequential decoding).
    /// </summary>
    public class BaseModelOutputWithPastAndCrossAttentions : ModelOutput
    {
        public torch.Tensor last_hidden_state { get; set; }
        public Cache past_key_values { get; set; }
        public List<torch.Tensor> hidden_states { get; set; }
        public List<torch.Tensor> attentions { get; set; }
        public List<torch.Tensor> cross_attentions { get; set; }
    }
}
