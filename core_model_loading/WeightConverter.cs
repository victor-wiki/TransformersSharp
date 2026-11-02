using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;

namespace TransformersSharp.core_model_loading
{
    public class WeightConverter : WeightTransform
    {
        public List<ConversionOps> operations { get; set; }
        public bool force_cpu { get; set; }

        public WeightConverter() { }

        public WeightConverter(string source_patterns, string target_patterns, List<ConversionOps> operations, bool force_cpu = false) : base(new List<string> { source_patterns }, new List<string>() { target_patterns })
        {
            this.Init(operations, force_cpu);
        }

        public WeightConverter(List<string> source_patterns, List<string> target_patterns, List<ConversionOps> operations, bool force_cpu = false) : base(source_patterns, target_patterns)
        {
            this.Init(operations, force_cpu);
        }

        private void Init(List<ConversionOps> operations, bool force_cpu)
        {
            this.operations = operations;
            this.force_cpu = force_cpu;

            if (ValueHelper.NumberToBoolNumber(this.source_patterns.Count - 1) + ValueHelper.NumberToBoolNumber(this.target_patterns.Count - 1) >= 2)
            {
                // We allow many-to-many only if we use an internal operation that can handle it
                if (!this.operations.Any(item => CoreModelLoading.INTERNAL_MANY_TO_MANY_CONVERSIONS.Contains(item.GetType())))
                {
                    throw new ValueError($"source keys={this.source_patterns.ToFridenlyString()}, target_patterns={this.target_patterns.ToFridenlyString()} but you can only have one to many, one to one or many to one.");
                }
            }

            if (this.operations == null || this.operations.Count == 0)
            {
                throw new ValueError("WeightConverter requires at least one operation.");
            }


        }
    }
}
