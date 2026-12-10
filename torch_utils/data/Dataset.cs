namespace TransformersSharp.torch_utils.data
{
    public abstract class Dataset<T> : IDisposable
    {
        public void Dispose()
        {
            this.Dispose(true);
            GC.SuppressFinalize(this);
        }

        public abstract long Count { get; }

        public abstract dynamic GetItem(long index);

        protected virtual void Dispose(bool disposing)
        {
        }
    }
}
