using SharpUtility.Helper;
using System.Diagnostics;
using TorchSharp.Modules;
using TransformersSharp.modeling_outputs;

namespace TransformersSharp.pipelines.pt_utils
{
    public class PipelineChunkIterator : PipelineIterator
    {
        public IEnumerator<ModelOutput> subiterator { get; set; }

        public PipelineChunkIterator(object loader, Delegate infer, int? loader_batch_size = null, Dictionary<string, dynamic> kwargs = null)
            : base(loader: loader, infer: infer, loader_batch_size: loader_batch_size, kwargs: kwargs)
        {

        }

        public override PipelineIterator iter()
        {
            this.iterator = (this.loader as List<dynamic>).GetEnumerator();
            this.subiterator = null;

            return this;
        }

        public override dynamic next()
        {
            if (this.subiterator is null)
            {
                this.iterator.MoveNext();

                var inputs = this.iterator.Current;

                var args = new Dictionary<dynamic, dynamic>() { { 0, inputs } };

                foreach (var (k, v) in this.kwargs)
                {
                    args.Add(k, v);
                }

                IEnumerable<ModelOutput> result = MethodHelper.Invoke(this.infer, args) as IEnumerable<ModelOutput>;

                this.subiterator = result.GetEnumerator();
            }

            dynamic processed = null;

            try
            {
                this.subiterator.MoveNext();

                processed = this.subiterator.Current;
            }
            catch (Exception ex)
            {
                // When a preprocess iterator ends, we can start looking at the next item
                // ChunkIterator will keep feeding until ALL elements of iterator
                // all have created their subiterator and have been iterating against.
                //
                // Another way to look at it, is we're basically flattening lists of lists
                // into a single list, but with generators
                throw ex; ////to do
            }

            return processed;
        }
    }
}
