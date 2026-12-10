using SharpUtility.Helper;
using TorchSharp;

namespace TransformersSharp.utils
{
    public class import_utils
    {
        public const string ACCELERATE_MIN_VERSION = "1.1.0";
        public const string BITSANDBYTES_MIN_VERSION = "0.46.1";
        public const string SCHEDULEFREE_MIN_VERSION = "1.2.6";
        public const string FSDP_MIN_VERSION = "1.12.0";
        public const string GGUF_MIN_VERSION = "0.10.0";
        public const string XLA_FSDPV2_MIN_VERSION = "2.2.0";
        public const string HQQ_MIN_VERSION = "0.2.1";
        public const string VPTQ_MIN_VERSION = "0.0.4";
        public const string TORCHAO_MIN_VERSION = "0.15.0";
        public const string COMPRESSED_TENSORS_MIN_VERSION = "0.15.0";
        public const string AUTOROUND_MIN_VERSION = "0.5.0";
        public const string TRITON_MIN_VERSION = "1.0.0";
        public const string KERNELS_MIN_VERSION = "0.16.0";
        public const string KERNELS_MAX_VERSION = "0.17.0";
        public const string MISTRAL_COMMON_MIN_VERSION = "1.11.5";

        public static bool is_training_run_on_sagemaker()
        {
            return Environment.GetEnvironmentVariables().Contains("SAGEMAKER_JOB_NAME");
        }

        /// <summary>
        /// Detect whether `env_variable` has been set to a true value in the environment
        /// </summary>
        /// <param name="env_variable"></param>
        /// <returns></returns>
        public static bool is_env_variable_true(string env_variable)
        {
            return ArrayHelper.GetArray("true", "1", "y", "yes", "on").Contains((Environment.GetEnvironmentVariable(env_variable) ?? "false").ToLower());
        }

        public static bool is_tokenizers_available()
        {
            return true; ////to do
        }

        public static bool is_sentencepiece_available()
        {
            return true; ////to do
        }

        public static bool is_g2p_en_available()
        {
            return true; ////to do
        }

        public static bool is_mistral_common_available()
        {
            return true; ////to do
        }

        public static bool is_torch_available()
        {
            return true; ////to do
        }

        public static bool is_torch_cuda_available()
        {
            if (is_torch_available())
            {
                return torch.cuda_is_available();
            }

            return false;
        }

        public static bool is_torch_mlu_available()
        {
            return false; ////to do
        }

        public static bool is_torch_npu_available()
        {
            return false; ////to do
        }

        /// <summary>
        ///  Checks if XPU acceleration is available via stock PyTorch (>=2.6) and
        ///  potentially if a XPU is in the environment.
        /// </summary>
        /// <param name="check_device"></param>
        /// <returns></returns>
        public static bool is_torch_xpu_available(bool check_device = false)
        {
            return false; ////to do
        }

        /// <summary>
        /// Checks if `torch.hpu` is available and potentially if a HPU is in the environment
        /// </summary>
        /// <returns></returns>
        public static bool is_torch_hpu_available()
        {
            return false; ////to do
        }

        /// <summary>
        /// Checks if `torch_musa` is installed and potentially if a MUSA is in the environment
        /// </summary>
        /// <param name="check_device"></param>
        /// <returns></returns>
        public static bool is_torch_musa_available(bool check_device = false)
        {
            return false; ////to do
        }

        public static bool is_torch_mps_available(string min_version = null)
        {
            return false; ////to do
        }

        public static bool is_rocm_platform()
        {
            if (is_torch_available())
            {
                ////to do
            }

            return false;
        }

        public static bool is_torch_distributed_available()
        {
            if (!is_torch_available())
            {
                return false;
            }

            return false; // torch.distributed.is_available(); ////to do
        }

        public static bool is_accelerate_available(string min_version = ACCELERATE_MIN_VERSION)
        {
            if (!is_torch_available())
            {
                return false;
            }

            return false; ////to do
        }

        public static bool is_peft_available()
        {
            return false; ////to do
        }

        public static bool is_kernels_available(string MIN_VERSION = KERNELS_MIN_VERSION, string MAX_VERSION = KERNELS_MAX_VERSION)
        {
            return false; ////to do
        }

        public static bool is_bitsandbytes_available(string min_version = BITSANDBYTES_MIN_VERSION)
        {
            return true;
        }

        public static bool is_flash_attn_2_available(bool kernels_fallback_ok = false)
        {
            return false; ////to do
        }

        public static bool is_flash_attn_3_available(bool kernels_fallback_ok = false)
        {
            return false; ////to do
        }

        public static bool is_flash_attn_4_available(bool kernels_fallback_ok = false)
        {
            return false; ////to do
        }

        public static bool is_torch_flex_attn_available()
        {
            return is_torch_available();
        }

        public static bool is_tracing(torch.Tensor tensor)
        {
            return false;////to do
        }

        public static bool is_mlx_available()
        {
            return false; ////to do
        }

        public static bool is_torchdynamo_compiling()
        {
            return false; ////to do
        }

        public static bool is_optimum_quanto_available()
        {
            return false; // is_optimum_available() && _is_package_available("optimum.quanto")[0] ////to do
        }

        public static bool is_hqq_available(string min_version = HQQ_MIN_VERSION)
        {
            return false; ////to do
        }
    }
}
