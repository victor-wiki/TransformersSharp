using System.Text.RegularExpressions;

namespace TransformersSharp.integrations
{
    public class hub_kernels
    {
        // Whether to allow hub kernels coming from untrusted repos, i.e. repos outside `kernels-community`
        public static bool ALLOW_ALL_KERNELS = false;

        /// <summary>
        /// Check whether `attn_implementation` matches a kernel pattern from the hub.
        /// </summary>
        /// <param name="attn_implementation"></param>
        /// <returns></returns>
        public static bool is_kernel(string attn_implementation)
        {
            return attn_implementation is not null && Regex.IsMatch(attn_implementation, @"^[^/:]+/[^/:]+(?:@[^/:]+)?(?::[^/:]+)?$");
        }
    }
}
