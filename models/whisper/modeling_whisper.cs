using NumSharp;
using TorchSharp;
using TorchSharpUtility.Helper;
using static TorchSharp.torch;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.models.whisper
{
    public class modeling_whisper
    {
        public static (Tensor, Tensor) eager_attention_forward(nn.Module module, torch.Tensor query, torch.Tensor key, torch.Tensor value,
            torch.Tensor attention_mask, float? scaling = null, float dropout = 0.0f, Dictionary<string, dynamic> kwargs = null)
        {
            if (scaling is null)
            {
                scaling = (float)Math.Pow(query.size(-1), -0.5f);
            }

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
        /// Returns sinusoids for positional embedding
        /// </summary>
        /// <param name="length"></param>
        /// <param name="channels"></param>
        /// <param name="max_timescale"></param>
        /// <returns></returns>
        public static torch.Tensor sinusoids(long length, long channels, float max_timescale = 10000)
        {
            if (channels % 2 != 0)
            {
                throw new ValueError($"Number of channels has to be divisible by 2 for sinusoidal positional embeddings, got {channels} channels.");
            }

            var log_timescale_increment = Math.Log(max_timescale) / (Math.Floor(channels / 2.0) - 1);
            var inv_timescales = torch.exp(-log_timescale_increment * torch.arange(Math.Floor(channels / 2.0)));
            var scaled_time = torch.arange(length).view(-1, 1) * inv_timescales.view(1, -1);

            return torch.cat([scaled_time.sin(), scaled_time.cos()], dim: 1);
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
        internal static NDArray _compute_mask_indices(long[] shape, float mask_prob, long mask_length, torch.Tensor attention_mask = null, int min_masks = 0)
        {
            var batch_size = shape[0];
            var sequence_length = shape[1];

            if (mask_length < 1)
            {
                throw new ValueError("`mask_length` has to be bigger than 0.");
            }

            if (mask_length > sequence_length)
            {
                throw new ValueError($"`mask_length` has to be smaller than `sequence_length`, but got `mask_length`: {mask_length}" +
                    $" and `sequence_length`: {sequence_length}`");
            }

            // epsilon is used for probabilistic rounding
            var epsilon = np.random.rand(1).item<float>();

            ///Given input length, compute how many spans should be masked
            Func<long, long> compute_num_masked_span = (input_length) =>
            {
                var num_masked_span = (long)(mask_prob * input_length * 1.0 / mask_length + epsilon);
                num_masked_span = Math.Max(num_masked_span, min_masks);

                // make sure num masked span <= sequence_length
                if (num_masked_span * mask_length > sequence_length)
                {
                    num_masked_span = (long)Math.Floor(sequence_length * 1.0 / mask_length);
                }

                // make sure num_masked span is also <= input_length - (mask_length - 1)
                if (input_length - (mask_length - 1) < num_masked_span)
                {
                    num_masked_span = Math.Max(input_length - (mask_length - 1), 0);
                }

                return num_masked_span;
            };

            // compute number of masked spans in batch
            var input_lengths = attention_mask is not null ? TorchHelper.GetInt64Array(attention_mask.detach().sum(-1).tolist()) : Enumerable.Repeat(sequence_length, (int)batch_size); ////to do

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

                // pick first sampled index that will serve as a dummy index to pad vector
                // to ensure same dimension for all batches due to probabilistic rounding
                // Picking first sample just pads those vectors twice.

                NDArray dummy_mask_idx = null;

                if (spec_aug_mask_idx.__len__() == 0)
                {
                    // this case can only happen if `input_length` is strictly smaller then
                    // `sequence_length` in which case the last token has to be a padding
                    // token which we can use as a dummy mask id
                    dummy_mask_idx = sequence_length - 1;
                }
                else
                {
                    dummy_mask_idx = spec_aug_mask_idx[0];
                }

                spec_aug_mask_idx = np.concatenate([spec_aug_mask_idx, np.ones(max_num_masked_span - num_masked_span, dtype : np.int32) * dummy_mask_idx]);
                
                spec_aug_mask_idxs.Add(spec_aug_mask_idx);                
            }

            var spec_aug_mask_idxs2 = np.concatenate(spec_aug_mask_idxs.ToArray(), axis: 0); ////to do

            // expand masked indices to masked spans
            spec_aug_mask_idxs2 = np.broadcast_to(spec_aug_mask_idxs2[":, :, None"], (batch_size, max_num_masked_span, mask_length));
            spec_aug_mask_idxs2 = spec_aug_mask_idxs2.reshape(batch_size, max_num_masked_span * mask_length);

            // add offset to the starting indexes so that indexes now create a span
            var offsets = np.arange(mask_length)["None, None, :"];

            offsets = np.broadcast_to(offsets, (batch_size, max_num_masked_span, mask_length)).reshape(batch_size, max_num_masked_span * mask_length);
            spec_aug_mask_idxs2 = spec_aug_mask_idxs2 + offsets;

            // ensure that we cannot have indices larger than sequence_length
            if(spec_aug_mask_idxs2.max().item<int>()>  sequence_length - 1)
            {
                spec_aug_mask_idxs2[spec_aug_mask_idxs2 > sequence_length - 1] = sequence_length - 1;
            }

            // scatter indices to mask
            np.take_along_axis(spec_aug_mask, spec_aug_mask_idxs2, 1 /*, -1*/); ////to do

            return spec_aug_mask;
        }

        /// <summary>
        /// Shift input ids one token to the right.
        /// </summary>
        /// <param name="input_ids"></param>
        /// <param name="pad_token_id"></param>
        /// <param name="decoder_start_token_id"></param>
        /// <returns></returns>
        public static torch.Tensor shift_tokens_right(torch.Tensor input_ids, int? pad_token_id, int decoder_start_token_id)
        {
            var shifted_input_ids = input_ids.new_zeros(input_ids.shape);
            shifted_input_ids[TensorIndex.Colon, 1..] = input_ids[TensorIndex.Colon, ..^1].clone();
            shifted_input_ids[TensorIndex.Colon, 0] = decoder_start_token_id;

            if(pad_token_id is null)
            {
                throw new ValueError("this.model.config.pad_token_id has to be defined.");
            }

            // replace possible -100 values in labels by `pad_token_id`
            shifted_input_ids.masked_fill_(shifted_input_ids == -100, pad_token_id);

            return shifted_input_ids;

        }
    }
}
