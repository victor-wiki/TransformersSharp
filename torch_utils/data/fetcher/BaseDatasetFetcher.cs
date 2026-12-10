namespace TransformersSharp.torch_utils.data.fetcher
{
    public abstract class BaseDatasetFetcher<T>
    {
        public Dataset<T> dataset { get; set; }
        public bool auto_collation { get; set; }
        public Delegate collate_fn { get; set; }
        public bool drop_last { get; set; }

        public BaseDatasetFetcher(Dataset<T> dataset, bool auto_collation, Delegate collate_fn, bool drop_last)
        {
            this.dataset = dataset;
            this.auto_collation = auto_collation;
            this.collate_fn = collate_fn;
            this.drop_last = drop_last;
        }

        public abstract T fetch(List<int?> possibly_batched_index);
    }
}
