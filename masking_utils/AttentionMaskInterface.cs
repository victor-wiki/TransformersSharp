using TransformersSharp.utils;

namespace TransformersSharp.masking_utils
{
    public class AttentionMaskInterface : GeneralInterface
    {
        public override Dictionary<string, Delegate> global_mapping
        {
            get
            {
                return new Dictionary<string, Delegate>() ////to do
                {
                    {"sdpa", utils.masking_utils.sdpa_mask},
                    {"eager", null /*eager_mask*/},
                    {"flash_attention_2", null /*flash_attention_mask*/},
                    {"flash_attention_3", null /*flash_attention_mask*/},
                    {"flash_attention_4", null /*flash_attention_mask*/},
                    {"flex_attention", null /*flex_attention_mask*/}
                };
            }
        }
    }
}
