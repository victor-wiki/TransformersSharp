using TransformersSharp.utils;

namespace TransformersSharp.integrations
{
    /// <summary>
    /// Interface for registering custom experts forward functions.
    /// </summary>
    public class ExpertsInterface : GeneralInterface
    {
        public override Dictionary<string, Delegate> global_mapping
        {
            get
            {
                return new Dictionary<string, Delegate>() ////to do
                {
                    {"deepgemm", null /* deepgemm_bf16_experts_forward*/},
                    {"batched_mm", null /*batched_mm_experts_forward*/},
                    {"grouped_mm", null /*grouped_mm_experts_forward*/},
                    {"sonicmoe", null /*sonicmoe_experts_forward*/}
                };
            }
        }
    }
}
