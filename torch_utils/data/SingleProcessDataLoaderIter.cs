using NumSharp;
using PyException.common;
using System;
using System.Collections.Generic;
using System.Text;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.torch_utils.data.fetcher;
using AssertionError = PyException.common.AssertionError;

namespace TransformersSharp.torch_utils.data
{
    public class SingleProcessDataLoaderIter : BaseDataLoaderIter
    {
        private BaseDatasetFetcher<dynamic> _dataset_fetcher;

        public SingleProcessDataLoaderIter(DataLoader loader) : base(loader)
        {
            if (this._timeout != 0)
            {
                throw new AssertionError("SingleProcessDataLoaderIter requires timeout == 0");
            }

            if (this._num_workers != 0)
            {
                throw new AssertionError("SingleProcessDataLoaderIter requires num_workers == 0");
            }

            // Adds forward compatibilities so classic DataLoader can work with DataPipes:
            // Taking care of distributed sharding
            if (this._dataset is IterDataPipe or MapDataPipe)
            {
                // For BC, use default SHARDING_PRIORITIES
                torch_utils.data.graph_settings.apply_sharding(this._dataset, this._world_size, this._rank); ////to do
            }

            this._dataset_fetcher = create_fetcher(
                this._dataset_kind,
                this._dataset,
                this._auto_collation,
                this._collate_fn,
                this._drop_last
            );
        }

        public BaseDatasetFetcher<dynamic> create_fetcher(DatasetKind kind, Dataset<dynamic> dataset, bool auto_collation, Delegate collate_fn, bool drop_last)
        {
            if (kind == DatasetKind.Map)
            {
                return new MapDatasetFetcher(dataset, auto_collation, collate_fn, drop_last);
            }
            else
            {
                return new IterableDatasetFetcher(dataset, auto_collation, collate_fn, drop_last);
            }
        }

        protected override dynamic _next_data()
        {
            var index = this._next_index().SelectMany(item=>item).ToList(); // may raise StopIteration
            var data = this._dataset_fetcher.fetch(index);  //may raise StopIteration

            if (this._pin_memory)
            {
                //data = pin_memory.pin_memory(data, this._pin_memory_device); ////to do
            }

            return data;
        }

        private IEnumerable<List<int?>> _next_index()
        {
            this._sampler_iter.MoveNext();  // may raise StopIteration

            yield return this._sampler_iter.Current;
        }
    }
}
