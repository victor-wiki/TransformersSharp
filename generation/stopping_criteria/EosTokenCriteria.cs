using System;
using System.Collections.Generic;
using System.Text;
using TorchSharp;
using TorchSharp.Modules;
using static Tensorboard.TensorShapeProto.Types;
using static TorchSharp.torch;

namespace TransformersSharp.generation.stopping_criteria
{
    /// <summary>
    /// This class can be used to stop generation whenever the "end-of-sequence" token is generated.
    /// By default, it uses the `model.generation_config.eos_token_id`.
    /// </summary>
    public class EosTokenCriteria:StoppingCriteria
    {
        public torch.Tensor eos_token_id { get; set; }

        public EosTokenCriteria(dynamic eos_token_id)
        {
            if (!(eos_token_id is torch.Tensor))
            {
                if (eos_token_id is int)
                {
                    eos_token_id = new int[] { eos_token_id };
                }

                eos_token_id = torch.tensor(eos_token_id);
            }

            this.eos_token_id = eos_token_id;
        }

        public override torch.Tensor call(torch.Tensor input_ids, List<torch.Tensor> scores, int new_token_length =1,  Dictionary<string, dynamic> kwargs = null)
        {
            this.eos_token_id = this.eos_token_id.to(input_ids.device);
            var is_done = torch.isin(input_ids[TensorIndex.Colon, ^new_token_length..], this.eos_token_id).any(dim: -1);

            return is_done;
        }
    }
}
