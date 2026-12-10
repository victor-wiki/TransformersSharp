using NumSharp;
using SharpUtility.Helper;
using TorchSharp;
using TorchSharpUtility.Helper;
using TransformersSharp.Helper;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.torch_utils.data.sampler
{
    /// <summary>
    /// Samples elements randomly. If without replacement, then sample from a shuffled dataset.
    /// 
    /// If with replacement, then user can specify :attr:`num_samples` to draw.
    /// </summary>
    public class RandomSampler : Sampler<dynamic>
    {
        public object data_source { get; set; }
        public bool replacement { get; set; }
        public int? _num_samples { get; set; }
        public torch.Generator generator { get; set; }
        public override int len => this.num_samples;

        public int num_samples
        {
            get
            {
                // dataset size might change at runtime
                if(this._num_samples is null)
                {
                    return LengthHelper.GetLength(this.data_source);
                }

                return this._num_samples.Value;
            }
        }

        public RandomSampler(object data_source, bool replacement = false, int? num_samples = null, torch.Generator generator = null)
        {
            this.data_source = data_source;
            this.replacement = replacement;
            this._num_samples = num_samples;
            this.generator = generator;

            if (this.num_samples <= 0)
            {
                throw new ValueError($"num_samples should be a positive integer value, but got num_samples={this.num_samples}");
            }
        }

        public override IEnumerator<dynamic> GetEnumerator()
        {
            var n = LengthHelper.GetLength(this.data_source);

            torch.Generator generator = null;

            if(this.generator is null)
            {
                var seed = (int)(torch.empty([], dtype : torch.int64).random_(0,1).item<long>()); ////to do
                generator = new torch.Generator();
                generator.manual_seed(seed);
            }
            else
            {
                generator = this.generator;
            }

            if(this.replacement)
            {
                foreach (var _ in RangeHelper.GetRange((int)(Math.Floor(this.num_samples * 1.0 / 32))))
                {
                    yield return TorchHelper.GetInt64Array(torch.randint(high: n, size: new torch.Size([32]), dtype: torch.int64, generator: generator).tolist());
                }
            }
            else
            {
                foreach(var _ in RangeHelper.GetRange((int)Math.Floor(this.num_samples *1.0 / n)))
                {
                    yield return TorchHelper.GetInt64Array(torch.randperm(n, generator: generator).tolist());
                }

                yield return TorchHelper.GetInt64Array(torch.randperm(n, generator: generator).tolist()).Take(this.num_samples % n).ToArray();
            }
        }       
    }
}
