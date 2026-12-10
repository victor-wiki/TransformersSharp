using System;
using System.Collections.Generic;
using System.Text;
using TorchSharp;
using TorchSharp.Modules;
using static Tensorboard.ApiDef.Types;
using static TorchSharp.torch;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// This processor can be used to suppress a list of tokens. The processor will set their log probs to `-inf` so
    /// that they are not generated.Originally created for
    /// [Whisper] (https://huggingface.co/docs/transformers/model_doc/whisper).
    /// </summary>
    public class SuppressTokensLogitsProcessor : LogitsProcessor
    {
        public torch.Tensor suppress_tokens { get; set; }


        public SuppressTokensLogitsProcessor(List<int> suppress_tokens, dynamic device = null)
        {
            device ??= "cpu";

            this.suppress_tokens = torch.tensor(suppress_tokens.ToArray(), device: device);
        }

        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            var vocab_tensor = torch.arange(scores.shape.LastOrDefault(), device: scores.device);
            var suppress_token_mask = torch.isin(vocab_tensor, this.suppress_tokens.to(scores.device));

            scores = torch.where(suppress_token_mask, float.NegativeInfinity, scores);

            return scores;
        }
    }
}
