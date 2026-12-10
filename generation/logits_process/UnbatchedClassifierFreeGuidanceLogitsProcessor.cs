using TorchSharp;
using TransformersSharp.cache_utils;
using static TorchSharp.torch;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// Logits processor for Classifier-Free Guidance (CFG). The processors computes a weighted average across scores
    /// from prompt conditional and prompt unconditional(or negative) logits, parameterized by the `guidance_scale`.
    /// The unconditional scores are computed internally by prompting `model` with the `unconditional_ids` branch.
    ///
    /// See[the paper] (https://huggingface.co/papers/2306.17806) for more information.
    /// </summary>
    public class UnbatchedClassifierFreeGuidanceLogitsProcessor : LogitsProcessor
    {
        public float guidance_scale { get; set; }
        public dynamic model { get; set; }
        public Dictionary<string, dynamic> unconditional_context { get; set; }


        public UnbatchedClassifierFreeGuidanceLogitsProcessor(float guidance_scale, dynamic model, torch.Tensor unconditional_ids = null, torch.Tensor unconditional_attention_mask = null, bool use_cache = true)
        {
            this.guidance_scale = guidance_scale;
            this.model = model;
            this.unconditional_context = new Dictionary<string, dynamic>()
            {
                {"input_ids", unconditional_ids },
                {"attention_mask", unconditional_attention_mask },
                {"use_cache", use_cache },
                {"past_key_values", null },
                {"first_pass", true }
            };
        }

        public torch.Tensor get_unconditional_logits(torch.Tensor input_ids)
        {
            torch.Tensor attention_mask = null;

            if (this.unconditional_context["first_pass"])
            {
                if (this.unconditional_context["input_ids"] is null)
                {
                    this.unconditional_context["input_ids"] = input_ids[TensorIndex.Colon, ^1..];
                }

                if (this.unconditional_context["attention_mask"] is null)
                {
                    this.unconditional_context["attention_mask"] = torch.ones_like(
                        this.unconditional_context["input_ids"], dtype: torch.@long
                    );
                }

                input_ids = this.unconditional_context["input_ids"];
                attention_mask = this.unconditional_context["attention_mask"];
                this.unconditional_context["first_pass"] = false;
            }
            else
            {
                attention_mask = torch.cat(
                    [
                        this.unconditional_context["attention_mask"],
                        torch.ones_like(input_ids[TensorIndex.Colon, ^1..], dtype: torch.@long),
                    ],
                    dim: 1
                );

                if (!this.unconditional_context["use_cache"])
                {
                    input_ids = torch.cat([this.unconditional_context["input_ids"], input_ids[TensorIndex.Colon, ^1..]], dim: 1);
                }
                else
                {
                    input_ids = input_ids[TensorIndex.Colon, ^1..];
                }

                this.unconditional_context["input_ids"] = input_ids;
                this.unconditional_context["attention_mask"] = attention_mask;
            }

            var @out = this.model( ////to do
                input_ids,
                attention_mask: attention_mask,
                use_cache: this.unconditional_context["use_cache"],
                past_key_values: this.unconditional_context["past_key_values"]
            );

            this.unconditional_context["past_key_values"] = @out.get<Cache>("past_key_values", null);

            return @out.logits;
        }

        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            scores = torch.nn.functional.log_softmax(scores, dim: -1);

            if(this.guidance_scale == 1)
            {
                return scores;
            }

            var logits = this.get_unconditional_logits(input_ids);

            var unconditional_logits = torch.nn.functional.log_softmax(logits[TensorIndex.Colon, -1], dim: -1);
            var scores_processed = this.guidance_scale * (scores - unconditional_logits) + unconditional_logits;

            return scores_processed;
        }
    }
}
