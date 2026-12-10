using SharpUtility.Helper;
using System.Reflection;

namespace TransformersSharp.torch_utils.data.fetcher
{
    public class MapDatasetFetcher : BaseDatasetFetcher<dynamic>
    {
        public MapDatasetFetcher(Dataset<dynamic> dataset, bool auto_collation, Delegate collate_fn, bool drop_last) : base(dataset, auto_collation, collate_fn, drop_last)
        {
        }

        public override dynamic fetch(List<int?> possibly_batched_index)
        {
            dynamic data = null;

            if(this.auto_collation)
            {
                MethodInfo methodInfo = MethodHelper.GetMethod(this.dataset.GetType(), "GetItems");

                if(methodInfo !=null)
                {
                    data = methodInfo.Invoke(this.dataset, [possibly_batched_index]);
                }
                else
                {
                    data = possibly_batched_index.Select(idx => this.dataset.GetItem(idx.Value)).ToList();
                }
            }
            else
            {
                data = this.dataset.GetItem(possibly_batched_index.FirstOrDefault().Value);
            }

            return this.collate_fn.DynamicInvoke(data); ////to do
        }
    }
}
