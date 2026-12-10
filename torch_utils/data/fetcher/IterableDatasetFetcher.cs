using PyException.common;
using System;
using System.Collections.Generic;
using System.Text;
using TorchSharp.Modules;
using TransformersSharp.pipelines.pt_utils;
using TransformersSharp.tokenization;

namespace TransformersSharp.torch_utils.data.fetcher
{
    public class IterableDatasetFetcher: BaseDatasetFetcher<dynamic>
    {
        public Delegate dataset_iter { get; set; }
        public bool ended { get; set; }

        public IterableDatasetFetcher(Dataset<dynamic> dataset, bool auto_collation, Delegate collate_fn, bool drop_last) : base(dataset, auto_collation, collate_fn, drop_last)
        {
            this.dataset_iter = (dataset as PipelineChunkIterator).iter;
            this.ended = false;
        }

        public override dynamic fetch(List<int?> possibly_batched_index)
        {
            if (this.ended)
            {
                throw new StopIteration();
            }

            var data = new List<dynamic>();

            if (this.auto_collation)
            {
                foreach (var _ in possibly_batched_index)
                {
                    try
                    {
                       var d = (this.dataset_iter.DynamicInvoke() as PipelineIterator).next();
                       data.Add(d); 
                    }
                    catch (Exception ex)
                    {
                        this.ended = true;
                        break;
                    }
                }

                if(data.Count ==0 || (this.drop_last && data.Count < possibly_batched_index.Count()))
                {
                    throw new StopIteration();
                }
            }
            else
            {
                data = this.dataset_iter.DynamicInvoke() as List<dynamic>;
            }

            return this.collate_fn.DynamicInvoke([data]);
        }
    }
}
