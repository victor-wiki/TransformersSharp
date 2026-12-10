using SharpUtility.Extension;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.torch_utils.data.sampler
{
    /// <summary>
    /// Wraps another sampler to yield a mini-batch of indices.
    /// </summary>
    public class BatchSampler<T> : Sampler<dynamic>
    {
        public Sampler<dynamic> sampler { get; set; }
        public int batch_size { get; set; }
        public bool drop_last { get; set; }

        public override int len
        {
            get
            {
                // Can only be called if this.sampler has __len__ implemented
                // We cannot enforce this condition, so we turn off typechecking for the
                // implementation below.
                // Somewhat related: see NOTE [ Lack of Default `__len__` in Python Abstract Base Classes ]
                if(this.drop_last)
                {
                    return (int)Math.Floor(this.sampler.len * 1.0 / this.batch_size);  // type: ignore[arg-type]
                }
                else
                {
                    return  (int)Math.Floor(((this.sampler).len + this.batch_size - 1)*1.0 / this.batch_size);  // type: ignore[arg-type]
                }
            }
        }

        public BatchSampler(Sampler<dynamic> sampler, int batch_size, bool drop_last)
        {
            // Since collections.abc.Iterable does not check for `__getitem__`, which
            // is one way for an object to be an iterable, we don't do an `isinstance`
            // check here.
            if (batch_size <= 0)
            {
                throw new ValueError($"batch_size should be a positive integer value, but got batch_size={batch_size}");
            }

            this.sampler = sampler;
            this.batch_size = batch_size;
            this.drop_last = drop_last;
        }

        public override IEnumerator<dynamic> GetEnumerator()
        {
            var sampler_iter = this.sampler.GetEnumerator();

            if (this.drop_last)
            {
                // Create multiple references to the same iterator
                var args = Enumerable.Repeat(sampler_iter, this.batch_size);

                foreach (IEnumerator<dynamic> batch_droplast in args)
                {
                    yield return batch_droplast;
                }
            }
            else
            {
                var batch = this.GetBatch( sampler_iter, batch_size);

                while (batch.HasValue())
                {
                    yield return batch;

                    batch = this.GetBatch(sampler_iter, batch_size);
                }               
            }           
        }
        private List<int?> GetBatch(IEnumerator<dynamic> enumerator, int batchSize)
        {
            var batch = new List<int?>(batchSize);

            while (batch.Count < batchSize && enumerator.MoveNext())
            {
                batch.Add(enumerator.Current);
            }

            return batch;
        }
    }
}
