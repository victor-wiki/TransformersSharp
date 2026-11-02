using TransformersSharp.utils;
using static TorchSharp.torch;

namespace TransformersSharp.distributed
{
    public class fsdp
    {
        /// <summary>
        /// Check if a module is managed by FSDP (1 or 2).
        /// </summary>
        /// <param name="module"></param>
        /// <returns></returns>
        public static bool is_fsdp_managed_module(nn.Module module)
        {
            if(!import_utils.is_torch_distributed_available())
            {
                return false;
            }

            return false; ////to do
        }

        /// <summary>
        /// Check if FSDP is active via Accelerate (env var based) — covers FSDP1 only.
        /// </summary>
        /// <returns></returns>
        public static bool is_fsdp_enabled()
        {
            return distributed.Utils.is_torch_distributed_initialized()
                && Convert.ToBoolean(Environment.GetEnvironmentVariable("ACCELERATE_USE_FSDP") ?? "False")
                && Convert.ToBoolean(Environment.GetEnvironmentVariable("FSDP_CPU_RAM_EFFICIENT_LOADING") ?? "False");
        }
    }
}
