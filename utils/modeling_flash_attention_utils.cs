using PyException.common;

namespace TransformersSharp.utils
{
    public class modeling_flash_attention_utils
    {
        private static dynamic _loaded_implementation = null;
        private static dynamic _flash_fn;
        private static dynamic _flash_varlen_fn;
        private static dynamic _flash_with_kvcache_fn;
        private static dynamic _pad_fn;
        private static dynamic _unpad_fn;
        private static dynamic _process_flash_kwargs_fn;

        public static readonly Dictionary<string, string> FLASH_ATTN_KERNEL_FALLBACK = new Dictionary<string, string>()
        {
            { "flash_attention_2", "kernels-community/flash-attn2" },
            { "flash_attention_3",import_utils. is_rocm_platform()? "kernels-community/aiter-flash-attn" : "kernels-community/vllm-flash-attn3"},
            { "flash_attention_4", "kernels-community/flash-attn4" }
        };

        public static readonly Dictionary<int, Dictionary<string, dynamic>> FLASH_ATTENTION_COMPATIBILITY_MATRIX = new Dictionary<int, Dictionary<string, dynamic>>()
        {
             {
                2, new Dictionary<string,dynamic>()
                {
                    {"flash_attn_version", 2},
                    {"general_availability_check", import_utils.is_flash_attn_2_available()},
                    {"pkg_availability_check", null}, ////to do
                    {"supported_devices", (
                        (import_utils.is_torch_cuda_available(), "cuda"),
                        (import_utils.is_torch_mlu_available(), "mlu"),
                        (import_utils.is_torch_npu_available(), "npu"),
                        (import_utils.is_torch_xpu_available(), "xpu")
                    )},
                    { "custom_supported_devices",(
                    (import_utils.is_torch_npu_available(), "Detect using FlashAttention2 on Ascend NPU."),
                    (
                        import_utils.is_torch_xpu_available(),
                        $"Detect using FlashAttention2 (via kernel `{FLASH_ATTN_KERNEL_FALLBACK["flash_attention_2"]}`) on XPU."
                    )
                        )
                    }
                }
            },
            {
                3, new Dictionary<string, dynamic>()
                {
                    {"flash_attn_version", 3},
                    {"general_availability_check", import_utils.is_flash_attn_3_available() },
                    {"pkg_availability_check", null }, ////to do
                    {"supported_devices", ((import_utils.is_torch_cuda_available(), "cuda")) },
                    {"cuda_min_major_version", 8 }  // Ampere
                }
            },
            {
                4, new Dictionary<string, dynamic>() {
                    {"flash_attn_version", 4 },
                    {"general_availability_check", import_utils.is_flash_attn_4_available() },
                    {"pkg_availability_check",  null}, ////to do
                    {"supported_devices", ((import_utils.is_torch_cuda_available(), "cuda"))},
                    {"cuda_min_major_version", 9}  // Hopper
            }
          }
        };

        /// <summary>
        /// Same as `lazy_import_flash_attention` but explicitly wrapping it with the paged implementation.
        /// </summary>
        /// <param name="implementation"></param>
        /// <param name="allow_all_kernels"></param>
        /// <returns></returns>
        public static (dynamic, dynamic) lazy_import_paged_flash_attention(string implementation, bool allow_all_kernels = false)
        {
            Func<dynamic, dynamic> paged_attention_forward = null; ////to do

            var ((_, flash_attn_varlen_func, flash_attn_with_kvcache_fn, _, _), _) = lazy_import_flash_attention(
                    implementation, attention_wrapper: paged_attention_forward, allow_all_kernels: allow_all_kernels
                );
            return (flash_attn_varlen_func, flash_attn_with_kvcache_fn);
        }

        /// <summary>
        /// Lazily import flash attention and return the respective functions + flags.
        /// </summary>
        /// <param name="implementation"></param>
        /// <param name="attention_wrapper"></param>
        /// <param name="allow_all_kernels"></param>
        /// <returns></returns>
        public static ((dynamic, dynamic, dynamic, dynamic, dynamic), dynamic) lazy_import_flash_attention(string implementation, Func<dynamic, dynamic> attention_wrapper = null, bool allow_all_kernels = false)
        {
            if (implementation is null && _loaded_implementation is null)
            {
                throw new ValueError("Could not find any flash attn implementation based on your environment.");
            }

            if (implementation is not null && _loaded_implementation != implementation)
            {
                _loaded_implementation = implementation;

                ////to do
            }

            return ((_flash_fn, _flash_varlen_fn, _flash_with_kvcache_fn, _pad_fn, _unpad_fn), _process_flash_kwargs_fn);
        }
    }
}
