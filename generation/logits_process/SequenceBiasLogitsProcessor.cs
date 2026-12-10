using SharpUtility.Extension;
using TorchSharp;
using static TorchSharp.torch;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] that applies an additive bias on sequences. The bias is applied to the last token of a sequence
    /// when the next generated token can complete it.Consequently, to take the most of biasing sequences with more than
    /// one token, consider using beam methods(to gracefully work around partially completed sequences that have a
    /// negative bias) and applying the bias to their prefixes(to ensure the bias is applied earlier).
    /// </summary>
    public class SequenceBiasLogitsProcessor : LogitsProcessor
    {
        public Dictionary<List<int>, float> sequence_bias { get; set; }
        public dynamic length_1_bias { get; set; }
        public bool prepared_bias_variables { get; set; }

        public SequenceBiasLogitsProcessor() { }
        

        public SequenceBiasLogitsProcessor(Dictionary<List<int>, float> sequence_bias)
        {
            this.Init(sequence_bias);
        }

        public void Init(Dictionary<List<int>, float> sequence_bias)
        {
            // After _convert_list_arguments_into_dict(), becomes dict[tuple[int, ...], float]
            this.sequence_bias = sequence_bias;
            this._validate_arguments();
            this._convert_list_arguments_into_dict();

            // Bias variables that will be populated on the first call (for retrocompatibility purposes, the vocabulary size
            // is inferred in the first usage, which inhibits initializing here)
            this.length_1_bias = null;
            this.prepared_bias_variables = false;
        }

        public override torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            // 1 - Prepares the bias tensors. This is only needed the first time the logit processor is called.
            if (!this.prepared_bias_variables)
            {
                this._prepare_bias_variables(scores);
            }

            // 2 - prepares an empty bias to add
            var bias = torch.zeros_like(scores);

            // 3 - include the bias from length = 1
            bias += this.length_1_bias;

            // 4 - include the bias from length > 1, after determining which biased sequences may be completed.
            foreach (var (sequence_ids, sequence_bias) in this.sequence_bias)
            {
                if (sequence_ids.Count == 1) // the sequence is of length 1, already applied
                {
                    continue;
                }

                if (sequence_ids.Count > input_ids.shape[1]) // the sequence is longer than the context, ignore
                {
                    continue;
                }

                var prefix_length = sequence_ids.Count - 1;
                var last_token = sequence_ids.LastOrDefault();

                var matching_rows = torch.eq(
                    input_ids[TensorIndex.Colon, ^prefix_length..],
                    torch.tensor(sequence_ids[..^1], dtype: input_ids.dtype, device: input_ids.device)
                ).prod(dim: 1);

                bias[TensorIndex.Colon, last_token] += torch.where(
                    matching_rows.@bool(),
                    torch.tensor(sequence_bias, device: input_ids.device),
                    torch.tensor(0.0, device: input_ids.device)
                );
            }

            // 5 - apply the bias to the scores
            var scores_processed = scores + bias;

            return scores_processed;
        }

        private void _prepare_bias_variables(torch.Tensor scores)
        {
            var vocabulary_size = scores.shape.LastOrDefault();

            // Check biased tokens out of bounds
            var invalid_biases = new List<int>();

            foreach (var sequence_ids in this.sequence_bias.Keys)
            {
                foreach (var token_id in sequence_ids)
                {
                    if (token_id >= vocabulary_size)
                    {
                        invalid_biases.Add(token_id);
                    }
                }
            }

            if (invalid_biases.Count > 0)
            {
                throw new ValueError($"The model vocabulary size is {vocabulary_size}, but the following tokens were being biased: " +
                    $"{invalid_biases.ToFridenlyString()}");
                ;
            }

            // Precompute the bias tensors to be applied. Sequences of length 1 are kept separately, as they can be applied
            // with simpler logic.
            this.length_1_bias = torch.zeros((vocabulary_size), dtype: torch.@float, device: scores.device);

            // Extract single-token sequences and their biases
            var single_token_ids = new List<int>();
            var single_token_biases = new List<float>();

            foreach (var (sequence_ids, bias) in this.sequence_bias)
            {
                if (sequence_ids.Count == 1)
                {
                    single_token_ids.Add(sequence_ids[0]);
                    single_token_biases.Add(bias);
                }
            }

            if (single_token_ids.HasValue()) // Only if we have any single-token sequences
            {
                this.length_1_bias[single_token_ids] = torch.tensor(single_token_biases, device: scores.device);
            }

            this.prepared_bias_variables = true;
        }

        private void _validate_arguments()
        {
            ////to do:ignore
        }

        /// <summary>
        /// BC: we used to accept `dict{tuple of tokens: float}` directly, now we expect a list
        /// </summary>
        private void _convert_list_arguments_into_dict()
        {
            ////to do:ignore
        }
    }
}
