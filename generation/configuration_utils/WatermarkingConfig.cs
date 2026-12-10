using SharpUtility.Helper;
using TransformersSharp.generation.logits_process;

namespace TransformersSharp.generation.configuration_utils
{
    /// <summary>
    /// Class that holds arguments for watermark generation and should be passed into `GenerationConfig` during `generate`.
    /// See [this paper](https://huggingface.co/papers/2306.04634) for more details on the arguments.
    /// </summary>
    public class WatermarkingConfig : BaseWatermarkingConfig
    {
        public float greenlist_ratio { get; set; }
        public float bias { get; set; }
        public int hashing_key { get; set; }
        public string seeding_scheme { get; set; }
        public int context_width { get; set; }

        public WatermarkingConfig(float greenlist_ratio = 0.25f, float bias = 2.0f, int hashing_key = 15485863, string seeding_scheme = "lefthash", int context_width = 1)
        {
            this.greenlist_ratio = greenlist_ratio;
            this.bias = bias;
            this.hashing_key = hashing_key;
            this.seeding_scheme = seeding_scheme;
            this.context_width = context_width;
        }

        public override WatermarkLogitsProcessor construct_processor(int vocab_size, string device)
        {
            return new WatermarkLogitsProcessor(vocab_size: vocab_size,
                        device: device,
                        greenlist_ratio: this.greenlist_ratio,
                        bias: this.bias,
                        hashing_key: this.hashing_key,
                        seeding_scheme: this.seeding_scheme,
                        context_width: this.context_width);
        }

        public override void validate()
        {
            var watermark_missing_arg_msg = "Some of the keys in `watermarking_config` are defined incorrectly. `{0}` should be {1}` " +
                "but found {2}";

            if (!ArrayHelper.GetArray("selfhash", "lefthash").Contains(this.seeding_scheme))
            {
                throw new Exception(string.Format(watermark_missing_arg_msg, "seeding_scheme", "[`selfhash`, `lefthash`]", this.seeding_scheme));
            }

            if (!(this.greenlist_ratio >= 0 && this.greenlist_ratio <= 1))
            {
                throw new Exception(string.Format(watermark_missing_arg_msg, "greenlist_ratio", "in range between 0.0 and 1.0", this.seeding_scheme));
            }

            if (!(this.context_width >= 1))
            {
                throw new Exception(string.Format(watermark_missing_arg_msg, "context_width", "a positive integer", this.context_width));
            }
        }
    }
}
