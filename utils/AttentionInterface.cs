using PyException.common;
using SharpUtility.Helper;
using TransformersSharp.integrations;

namespace TransformersSharp.utils
{
    public class AttentionInterface : GeneralInterface
    {
        public override Dictionary<string, Delegate> global_mapping
        {
            get
            {
                return new Dictionary<string, Delegate>() ////to do
                {
                    {"flash_attention_4", null /* flash_attention_forward*/},
                    {"flash_attention_3", null /*flash_attention_forward*/},
                    {"flash_attention_2", null /*flash_attention_forward*/},
                    {"flex_attention", null /*flex_attention_forward*/},
                    {"sdpa", sdpa_attention.sdpa_attention_forward},
                    {"paged|flash_attention_4", null /*paged_attention_forward*/},
                    {"paged|flash_attention_3", null /*paged_attention_forward*/},
                    {"paged|flash_attention_2", null /*paged_attention_forward*/},
                    {"paged|sdpa", null /*sdpa_attention_paged_forward*/},
                    {"paged|eager", null /*eager_paged_attention_forward*/}
                };
            }
        }

        /// <summary>
        /// Return the requested `attn_implementation`. Also strictly check its validity, and raise if invalid.
        /// </summary>
        /// <param name="attn_implementation"></param>
        /// <param name="default"></param>
        /// <returns></returns>
        public dynamic get_interface(string attn_implementation, dynamic @default)
        {
            if (attn_implementation is null)
            {
                LogHelper.LogWarnning("You tried to access the `AttentionInterface` with a `config._attn_implementation` set to `None`. This " +
                    "is expected if you use an Attention Module as a standalone Module. If this is not the case, something went " +
                    "wrong with the dispatch of `config._attn_implementation`");
            }
            else if (attn_implementation != "eager" && !this.keys().Contains(attn_implementation))
            {
                throw new ValueError($"`{attn_implementation}` is not a valid attention implementation registered in the `AttentionInterface`");
            }

            return this.get(attn_implementation, @default);
        }
    }
}
