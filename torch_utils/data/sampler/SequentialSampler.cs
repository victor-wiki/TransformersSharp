using SharpUtility.Helper;
using TransformersSharp.Helper;

namespace TransformersSharp.torch_utils.data.sampler
{
    /// <summary>
    /// Samples elements sequentially, always in the same order.
    /// </summary>
    public class SequentialSampler:Sampler<dynamic>
    {
        public object data_source { get; set; }
        public override int len => LengthHelper.GetLength(data_source);

        public SequentialSampler(object data_source)
        {
            this.data_source = data_source;
        }

        public override IEnumerator<dynamic> GetEnumerator()
        {
            yield return RangeHelper.GetRange(LengthHelper.GetLength(this.data_source));
        }
    }
}
