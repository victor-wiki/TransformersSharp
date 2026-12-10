using NumSharp;
using SharpUtility.Helper;
using TorchSharp;
using TorchSharpUtility.Helper;
using TransformersSharp.Helper;
using static TorchSharp.torch;

namespace TransformersSharp.models.wav2vec2
{
    public class modeling_wav2vec2
    {
        public const string WAV2VEC2_ADAPTER_PT_FILE = "adapter.{0}.bin";
        public const string WAV2VEC2_ADAPTER_SAFE_FILE = "adapter.{0}.safetensors";

        public static (Tensor, Tensor) eager_attention_forward(nn.Module module, Tensor query, Tensor key, Tensor value,
                                                      Tensor attention_mask = null, float? scaling = null, float dropout = 0.0f, Dictionary<string, dynamic> kwargs = null)
        {
            if (scaling is null)
            {
                scaling = (float)Math.Pow(query.size(-1), -0.5);
            }

            // Take the dot product between "query" and "key" to get the raw attention scores.
            var attn_weights = torch.matmul(query, key.transpose(2, 3)) * scaling;

            if (attention_mask is not null)
            {
                attn_weights = attn_weights + attention_mask;
            }

            attn_weights = nn.functional.softmax(attn_weights, dim: -1);
            attn_weights = nn.functional.dropout(attn_weights, p: dropout, training: module.training);

            var attn_output = torch.matmul(attn_weights, value);
            attn_output = attn_output.transpose(1, 2).contiguous();

            return (attn_output, attn_weights);
        }


        /// <summary>
        /// Computes random mask spans for a given shape. Used to implement [SpecAugment: A Simple Data Augmentation Method for
        /// ASR](https://huggingface.co/papers/1904.08779). Note that this method is not optimized to run on TPU and should be run on
        /// CPU as part of the preprocessing during training.
        /// </summary>
        /// <param name="shape"></param>
        /// <param name="mask_prob"></param>
        /// <param name="mask_length"></param>
        /// <param name="attention_mask"></param>
        /// <param name="min_masks"></param>
        /// <returns></returns>
        public static NDArray compute_mask_indices((long, long) shape, float mask_prob, int mask_length, Tensor attention_mask = null, int min_masks = 0)
        {
            var (batch_size, sequence_length) = shape;

            if (mask_length < 1)
            {
                throw new ValueError($"`mask_length` has to be smaller than `sequence_length`, but got `mask_length`: {mask_length}" +
                    $" and `sequence_length`: {sequence_length}`");
            }

            // epsilon is used for probabilistic rounding
            var epsilon = np.random.rand(1).item<float>();

            ///Given input length, compute how many spans should be masked
            Func<long, long> compute_num_masked_span = (input_length) =>
            {
                var num_masked_span = (long)(mask_prob * input_length / mask_length + epsilon);
                num_masked_span = Math.Max(num_masked_span, min_masks);

                // make sure num masked span <= sequence_length
                if (num_masked_span * mask_length > sequence_length)
                {
                    num_masked_span = (int)Math.Floor(sequence_length * 1.0 / mask_length);
                }

                // make sure num_masked span is also <= input_length - (mask_length - 1)
                if (input_length - (mask_length - 1) < num_masked_span)
                {
                    num_masked_span = Math.Max(input_length - (mask_length - 1), 0);
                }

                return num_masked_span;
            };

            // compute number of masked spans in batch
            var input_lengths = attention_mask is not null ? TorchHelper.GetInt64Array(attention_mask.detach().sum(-1).tolist()) : RangeHelper.GetRange((int)batch_size).Select(item => sequence_length).ToArray();

            // SpecAugment mask to fill
            var spec_aug_mask = np.zeros((batch_size, sequence_length), dtype: np.@bool);
            var spec_aug_mask_idxs = new List<NDArray>();

            var max_num_masked_span = compute_num_masked_span(sequence_length);

            if (max_num_masked_span == 0)
            {
                return spec_aug_mask;
            }

            foreach (var input_length in input_lengths)
            {
                // compute num of masked spans for this input
                var num_masked_span = compute_num_masked_span(input_length);

                // get random indices to mask
                var spec_aug_mask_idx = np.random.choice(np.arange(input_length - (mask_length - 1)), num_masked_span, replace: false);

                long dummy_mask_idx = 0;

                // pick first sampled index that will serve as a dummy index to pad vector
                // to ensure same dimension for all batches due to probabilistic rounding
                // Picking first sample just pads those vectors twice.
                if (LengthHelper.GetNDArrayLength(spec_aug_mask_idx) == 0)
                {
                    // this case can only happen if `input_length` is strictly smaller then
                    // `sequence_length` in which case the last token has to be a padding
                    // token which we can use as a dummy mask id
                    dummy_mask_idx = sequence_length - 1;
                }
                else
                {
                    dummy_mask_idx = spec_aug_mask_idx[0].item<long>(); ////to do
                }

                spec_aug_mask_idx = np.concatenate([spec_aug_mask_idx, np.ones(max_num_masked_span - num_masked_span, dtype: np.int32) * dummy_mask_idx]);

                spec_aug_mask_idxs.Add(spec_aug_mask_idx);
            }

            var array = spec_aug_mask_idxs.Select(item => item.GetData<long>().ToArray()).ToArray();

            var spec_aug_mask_idxs_array = np.array(array);

            // expand masked indices to masked spans
            var ndim = spec_aug_mask_idxs_array.ndim;
            var new_dimension = np.expand_dims(spec_aug_mask_idxs_array, ndim);
            spec_aug_mask_idxs_array = np.broadcast_to(new_dimension, new Shape(batch_size, max_num_masked_span, mask_length));

            spec_aug_mask_idxs_array = spec_aug_mask_idxs_array.reshape(batch_size, max_num_masked_span * mask_length);

            // add offset to the starting indexes so that indexes now create a span
            var offsets = np.arange(mask_length).reshape(1, 1, mask_length);

            offsets = np.broadcast_to(offsets, (batch_size, max_num_masked_span, mask_length)).reshape(batch_size, max_num_masked_span * mask_length);

            spec_aug_mask_idxs_array = spec_aug_mask_idxs_array + offsets;

            // ensure that we cannot have indices larger than sequence_length
            if (spec_aug_mask_idxs_array.max().item<long>() > sequence_length - 1)
            {
                spec_aug_mask_idxs_array[spec_aug_mask_idxs_array > sequence_length - 1] = sequence_length - 1;
            }

            // scatter indices to mask
            np.take_along_axis(spec_aug_mask, spec_aug_mask_idxs_array, 1 /*,-1*/); ////to do

            return spec_aug_mask;
        }
    }
}
