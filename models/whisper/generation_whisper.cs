using SharpUtility.Helper;
using TorchSharp;
using TransformersSharp.Helper;
using static TorchSharp.torch;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.models.whisper
{
    public class generation_whisper
    {
        /// <summary>
        /// skip_ending_double_timestamps: when the segment ended with two timestamp tokens, whether to ignore the last timestamp token
        /// see https://github.com/huggingface/transformers/pull/35750
        /// </summary>
        /// <param name="current_segments"></param>
        /// <param name="pad_token_id"></param>
        /// <param name="device"></param>
        /// <param name="padding_side"></param>
        /// <param name="padding"></param>
        /// <param name="bos_token_tensor"></param>
        /// <param name="cut_off_length"></param>
        /// <param name="return_token_timestamps"></param>
        /// <param name="force_unique_generate_call"></param>
        /// <param name="skip_ending_double_timestamps"></param>
        /// <param name="timestamp_begin"></param>
        /// <returns></returns>
        internal static (dynamic, torch.Tensor) _pad_to_max_length(List<List<Dictionary<string, dynamic>>> current_segments, long? pad_token_id,
                            Device device, string padding_side = "right", string padding = "longest",
                            torch.Tensor bos_token_tensor = null, long? cut_off_length = null, bool return_token_timestamps = false,
                            bool? force_unique_generate_call = false, bool skip_ending_double_timestamps = false,
                            float? timestamp_begin = null)
        {
            var max_total_length = 0l;
            dynamic sequences = new List<torch.Tensor>();
            var token_timestamps_list = new List<torch.Tensor>();

            if(!ArrayHelper.GetArray("right", "left").Contains(padding_side))
            {
                throw new ValueError($"`padding_side` must be either 'right' or 'left', not {padding_side}");
            }
            else if(padding == "max_length" && cut_off_length is null)
            {
                throw new ValueError("`cut_off_length` must be specified when `padding='max_length'`");
            }

            if(force_unique_generate_call == true)
            {
                var sequences_list = new List<torch.Tensor>();
                var timestamps_list = new List<torch.Tensor>();

                foreach(var segments in current_segments)
                {
                    var result = segments[0]["result"];

                    sequences_list.Add(result is torch.Tensor ? result : result["sequences"] as torch.Tensor);

                    if (return_token_timestamps)
                    {
                        timestamps_list.Add(result["token_timestamps"]);
                    }
                }

                sequences = torch.stack(sequences_list, dim : 0);

                if(return_token_timestamps)
                {
                    var token_timestamps = torch.stack(timestamps_list, dim: 0);

                    return (sequences, token_timestamps);
                }

                return (sequences, null);
            }

            foreach(var current_segment_list in current_segments)
            {
                if(current_segment_list is not null && current_segment_list.Count > 0)
                {
                    var sequences_list = new List<torch.Tensor>();

                    foreach(var d in current_segment_list)
                    {
                        if(skip_ending_double_timestamps && LengthHelper.GetLength(d["tokens"]) > 2 && d["tokens"].TakeLast(2).FirstOrDefault() >= timestamp_begin)
                        {
                            // the segment finishes with two timestamp tokens
                            // we need to ignore the last timestamp token
                            // see https://github.com/huggingface/transformers/pull/34537
                            sequences_list.Add(d["tokens"].SkipLast(1).ToList());
                        }
                        else
                        {
                            sequences_list.Add(d["tokens"]);
                        }
                    }

                    var sequence = torch.cat(sequences_list, dim: -1);

                    torch.Tensor token_timestamps = null;

                    if (return_token_timestamps)
                    {
                       token_timestamps = torch.cat(current_segment_list.Select(d => d["result"]["token_timestamps"][(int)d["idxs"][0]..(int)d["idxs"][1]] as torch.Tensor).ToList(), dim: -1);
                    }

                    if(cut_off_length is not null)
                    {
                        sequence = sequence[^(int)cut_off_length.Value..];

                        if (return_token_timestamps)
                        {
                            token_timestamps = token_timestamps[^(int)cut_off_length.Value..];
                        }
                    }

                    if(bos_token_tensor is not null)
                    {
                        sequence = torch.cat([bos_token_tensor, sequence]);

                        if(return_token_timestamps)
                        {
                            token_timestamps = torch.cat([torch.ones_like(bos_token_tensor, device : device) * 0.0, token_timestamps]);
                        }
                    }

                    sequences.Add(sequence);

                    if(return_token_timestamps)
                    {
                        token_timestamps_list.Add(token_timestamps);
                    }

                    max_total_length = Math.Max(max_total_length, LengthHelper.GetLength(sequences.LastOrDefault()));
                }
                else if(bos_token_tensor is not null)
                {
                    sequences.Add(bos_token_tensor);

                    if(return_token_timestamps)
                    {
                        token_timestamps_list.Add(torch.ones_like(bos_token_tensor, device: device) * 0.0);
                    }
                }
                else
                {
                    sequences.Add(torch.tensor(new long[] { }, device: device));

                    if(return_token_timestamps)
                    {
                        token_timestamps_list.Add(torch.tensor(new long[] { }, device: device));
                    }
                }
            }

            max_total_length = padding == "max_length" ? (cut_off_length + 1).Value : max_total_length;

            foreach(var i in RangeHelper.GetRange(current_segments.Count))
            {
                long pad_length = max_total_length - LengthHelper.GetLength(sequences[i]);
                long[] pad = padding_side == "right" ? [0, pad_length] : [pad_length, 0];

                sequences[i] = nn.functional.pad(sequences[i], pad: pad, value: pad_token_id.Value);

                if(return_token_timestamps)
                {
                    token_timestamps_list[i] = nn.functional.pad(
                                                    token_timestamps_list[i],
                                                    pad: pad,
                                                    value: LengthHelper.GetLength(token_timestamps_list[i]) > 0 ? token_timestamps_list[i][-1].item<double>() : 0.0d
                                                );
                }
            }

            sequences = torch.stack(sequences, dim : 0);

            if(return_token_timestamps)
            {
                var token_timestamps = torch.stack(token_timestamps_list, dim: 0);

                return (sequences, token_timestamps);
            }
            else
            {
                return (sequences, null);
            }
        }
    }
}
