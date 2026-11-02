namespace TransformersSharp.integrations
{
    public class FP8ExpertsInterface : ExpertsInterface
    {
        public override Dictionary<string, Delegate> global_mapping
        {
            get
            {
                return new Dictionary<string, Delegate>() ////to do
                {
                    {"batched_mm", null /* fp8_batched_mm_experts_forward*/},
                    {"grouped_mm", null /*fp8_grouped_mm_experts_forward*/},
                    {"deepgemm", null /*deepgemm_fp8_fp4_experts_forward*/},
                    {"deepgemm_megamoe", null /*deepgemm_fp8_fp4_megamoe_experts_forward*/}
                };
            }
        }
    }
}
