using SharpUtility.Extension;
using TorchSharp;
using TransformersSharp.configuration_utils;
using TransformersSharp.generation.logits_process;
using static TorchSharp.torch;

namespace TransformersSharp.generation.utils
{
    public class generation_utils
    {
        public static readonly string[] MULTIMODAL_INPUTS_TO_DROP_OUTSIDE_PREFILL = 
        [
            "pixel_values",
            "pixel_mask",
            "input_features",
            "input_features_mask",
            "pixel_values_videos",
            "num_local_patches",
            "high_res_pixel_values",
            "image_patches_indices",
            "image_patches",
            "image_sizes",
            "image_sizes_videos",
            "pixel_attention_mask",
            "pixel_values_images",
            "num_local_patches"
        ];

        // Variable names used to hold the cache at generation time
        public static readonly string[] ALL_CACHE_NAMES = [
            "past_key_values",  // default
            "cache_params",  // mamba-based models
            "state",  // rwkv
            "mems",  // xlnet
            "past_buckets_states"  // reformer
        ];

        public static readonly Dictionary<string, string> GENERATION_MODES_MAPPING = new Dictionary<string, string>()
        {
            {GenerationMode.SAMPLE, "_sample"},
            {GenerationMode.GREEDY_SEARCH, "_sample"},
            {GenerationMode.BEAM_SEARCH, "_beam_search"},
            {GenerationMode.BEAM_SAMPLE, "_beam_search"},
            {GenerationMode.ASSISTED_GENERATION, "_assisted_decoding"},
            // Deprecated methods
            {GenerationMode.DOLA_GENERATION, "transformers-community/dola"},
            {GenerationMode.CONTRASTIVE_SEARCH, "transformers-community/contrastive-search"},
            {GenerationMode.GROUP_BEAM_SEARCH, "transformers-community/group-beam-search"},
            {GenerationMode.CONSTRAINED_BEAM_SEARCH, "transformers-community/constrained-beam-search"}
        };

        /// <summary>
        /// Undo the last `num_steps` decoding steps, so that they leave no trace in what `generate` returns.
        /// Note that the cache entries those steps wrote are dropped by `DeferredStopCheck.finish` instead.
        /// </summary>
        /// <param name="num_steps"></param>
        /// <param name="input_ids"></param>
        /// <returns></returns>
        internal static (torch.Tensor, List<torch.Tensor>, List<torch.Tensor>, List<torch.Tensor>, List<torch.Tensor>, List<torch.Tensor>) 
            _undo_generation_steps(int num_steps, torch.Tensor input_ids, List<torch.Tensor> scores, List<torch.Tensor> raw_logits,
                                   List<torch.Tensor> decoder_attentions, List<torch.Tensor> cross_attentions, List<torch.Tensor> decoder_hidden_states)
        {
            // `[:-0]` is `[:0]`, which would empty everything rather than leave it alone
            if (num_steps == 0)
            {
                return (input_ids, scores, raw_logits, decoder_attentions, cross_attentions, decoder_hidden_states);
            }

            return (input_ids[TensorIndex.Ellipsis, ..^num_steps],
                    scores.HasValue()? scores.SkipLast(num_steps).ToList() : scores,
                    raw_logits.HasValue() ? raw_logits.SkipLast(num_steps).ToList() : raw_logits,
                    decoder_attentions.HasValue() ? decoder_attentions.SkipLast(num_steps).ToList() : decoder_attentions,
                    cross_attentions.HasValue() ? cross_attentions.SkipLast(num_steps).ToList() : cross_attentions,
                    decoder_hidden_states.HasValue() ? decoder_hidden_states.SkipLast(num_steps).ToList() : decoder_hidden_states
                );
        }
    }
}
