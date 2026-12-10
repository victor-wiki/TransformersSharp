using TorchSharp;
using TorchSharpUtility.Helper;

namespace TransformersSharp.generation.logits_process
{
    /// <summary>
    /// [`LogitsProcessor`] that enforces that specified sequences will never be selected.
    /// </summary>
    public class NoBadWordsLogitsProcessor : SequenceBiasLogitsProcessor
    {
        public List<List<int>> bad_words_ids { get; set; }

        public NoBadWordsLogitsProcessor() { }

        public NoBadWordsLogitsProcessor(List<List<int>> bad_words_ids, dynamic eos_token_id = null)
        {
            this.bad_words_ids = bad_words_ids;
            this._validate_arguments();

            // Filter EOS token from bad_words_ids
            if(eos_token_id is not null)
            {
                if(!(eos_token_id is torch.Tensor))
                {
                    if (eos_token_id is int)
                    {
                        eos_token_id = new int[]{ eos_token_id };
                    }

                    eos_token_id = torch.tensor(eos_token_id);
                }

                int[] eos_token_id_list = TorchHelper.GetInt32Array(eos_token_id.tolist());  // convert to python list before
                bad_words_ids = bad_words_ids.Where(bad_token_seq => eos_token_id_list.All(i => !bad_token_seq.SequenceEqual([i]))).ToList();
            }

            // Forbidding a sequence is equivalent to setting its bias to -inf
            var sequence_bias = bad_words_ids.ToDictionary(sequence => sequence, sequence=> float.NegativeInfinity);

            base.Init(sequence_bias);
        }

        private void _validate_arguments()
        {
            ////to do: ignore
        }
    }
}
