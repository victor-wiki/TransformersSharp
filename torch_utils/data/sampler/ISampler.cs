namespace TransformersSharp.torch_utils.data.sampler
{
    public interface ISampler<out T> : IEnumerable<T>
    {
        IEnumerator<T> GetEnumerator();
    }
}
