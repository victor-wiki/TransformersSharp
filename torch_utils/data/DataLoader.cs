using SharpUtility.Helper;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text;
using Tensorboard;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.tokenization;
using TransformersSharp.torch_utils.data.sampler;
using TransformersSharp.utils;
using static Tensorboard.CostGraphDef.Types;
using static TorchSharp.torch.utils.data;
using ValueError = PyException.common.ValueError;

namespace TransformersSharp.torch_utils.data
{
    /// <summary>
    /// Data loader combines a dataset and a sampler, and provides an iterable over the given dataset.
    /// 
    /// The :class:`~torch.utils.data.DataLoader` supports both map-style and
    /// iterable-style datasets with single- or multi-process loading, customizing
    /// loading order and optional automatic batching (collation) and memory pinning.
    /// 
    /// See :py:mod:`torch.utils.data` documentation page for more details.
    /// </summary>
    /// <typeparam name="T"></typeparam>
    public class DataLoader
    {
        private bool __initialized;
        private BaseDataLoaderIter _iterator;
        internal DatasetKind _dataset_kind;
        internal bool _auto_collation => this.batch_sampler is not null;
        internal dynamic _IterableDataset_len_called = null;

        internal ISampler<dynamic> _index_sampler
        {
            get
            {
                if (this._auto_collation)
                {
                    return this.batch_sampler;
                }
                else
                {
                    return this.sampler;
                }
            }
        }

        public Dataset<dynamic> dataset { get; set; }
        public int? batch_size { get; set; }
        public int num_workers { get; set; }
        public bool pin_memory { get; set; }
        public bool drop_last { get; set; }
        public float timeout { get; set; }
        public Sampler<dynamic> sampler { get; set; }
        public BatchSampler<dynamic> batch_sampler { get; set; }
        public string pin_memory_device { get; set; }
        public int? prefetch_factor { get; set; }
        public Func<List<dynamic>, dynamic> worker_init_fn { get; set; }
        public dynamic multiprocessing_context { get; set; }
        public bool in_order { get; set; }
        public torch.Generator generator { get; set; }
        public Delegate collate_fn { get; set; }
        public bool persistent_workers { get; set; }

        public DataLoader(Dataset<dynamic> dataset, int? batch_size = 1, dynamic shuffle = null, Sampler<dynamic> sampler = null,
        BatchSampler<dynamic> batch_sampler = null, int num_workers = 0, Delegate collate_fn = null, bool pin_memory = false,
        bool drop_last = false, float timeout = 0, Func<List<dynamic>, dynamic> worker_init_fn = null, dynamic multiprocessing_context = null,
        dynamic generator = null, int? prefetch_factor = null, bool persistent_workers = false, string pin_memory_device = "", bool in_order = true)
        {
            if (num_workers < 0)
            {
                throw new ValueError("num_workers option should be non-negative; " +
                                     "use num_workers=0 to disable multiprocessing.");
            }

            if (timeout < 0)
            {
                throw new ValueError("timeout option should be non-negative");
            }

            if (num_workers == 0 && prefetch_factor is not null)
            {
                throw new ValueError("prefetch_factor option could only be specified in multiprocessing." +
                                     "let num_workers > 0 to enable multiprocessing, otherwise set prefetch_factor to None.");
            }
            else if (num_workers > 0 && prefetch_factor is null)
            {
                prefetch_factor = 2;
            }
            else if (prefetch_factor is not null && prefetch_factor < 0)
            {
                throw new ValueError("prefetch_factor option should be non-negative");
            }

            if (persistent_workers && num_workers == 0)
            {
                throw new ValueError("persistent_workers option needs num_workers > 0");
            }

            this.dataset = dataset;
            this.num_workers = num_workers;
            this.prefetch_factor = prefetch_factor;
            this.pin_memory = pin_memory;
            this.pin_memory_device = pin_memory_device;
            this.timeout = timeout;
            this.worker_init_fn = worker_init_fn;
            this.multiprocessing_context = multiprocessing_context;
            this.in_order = in_order;

            // Adds forward compatibilities so classic DataLoader can work with DataPipes:
            // _DataPipeSerializationWrapper container makes it easier to serialize without redefining pickler

            if (dataset is IterDataPipe)
            {
                ////to do
            }
            else if (dataset is MapDataPipe)
            {
                ////to do
            }

            // Arg-check dataset related before checking samplers because we want to
            // tell users that iterable-style datasets are incompatible with custom
            // samplers first, so that they don't learn that this combo doesn't work
            // after spending time fixing the custom sampler errors.
            if (dataset is IterableDataset)
            {
                this._dataset_kind = DatasetKind.Iterable;

                if (dataset is IterDataPipe)
                {
                    if(shuffle is not null)
                    {
                        dataset = torch_utils.data.graph_settings.apply_shuffle_settings(dataset, shuffle : shuffle);
                    }
                }
                // We cannot check `shuffle is not None` here, since previously `shuffle=False` was the default.
                else if (shuffle != false && shuffle != null)
                {
                    throw new ValueError($"DataLoader with IterableDataset: expected unspecified shuffle option, but got shuffle={shuffle}");
                }

                if (sampler is not null)
                {
                    // See NOTE [ Custom Samplers and IterableDataset ]
                    throw new ValueError($"DataLoader with IterableDataset: expected unspecified sampler option, but got sampler={sampler}");
                }
                else if (batch_sampler is not null)
                {
                    // See NOTE [ Custom Samplers and IterableDataset ]
                    throw new ValueError("DataLoader with IterableDataset: expected unspecified " +
                                        $"batch_sampler option, but got batch_sampler={batch_sampler}");
                }
            }           
            else
            {
                shuffle = generic.isTrueValue(shuffle);
                this._dataset_kind = DatasetKind.Map;
            }

            if (sampler is not null && generic.isTrueValue((shuffle)))
            {
                throw new ValueError("sampler option is mutually exclusive with shuffle");
            }

            if (batch_sampler is not null)
            {
                // auto_collation with custom batch_sampler
                if (batch_size != 1 || generic.isTrueValue(shuffle) || sampler is not null || drop_last)
                {
                    throw new ValueError("batch_sampler option is mutually exclusive " +
                                         "with batch_size, shuffle, sampler, and " +
                                         "drop_last");
                }

                batch_size = null;
                drop_last = false;
            }
            else if (batch_size is null)
            {
                // no auto_collation
                if (drop_last)
                {
                    throw new ValueError("batch_size=None option disables auto-batching " +
                                         "and is mutually exclusive with drop_last");
                }
            }

            if (sampler is null) // give default samplers
            {
                if (this._dataset_kind == DatasetKind.Iterable)
                {
                    // See NOTE [ Custom Samplers and IterableDataset ]
                    sampler = new InfiniteConstantSampler<object>();
                }
                else // map-style
                {
                    if (generic.isTrueValue(shuffle))
                    {
                        sampler = new RandomSampler(dataset, generator: generator);  // type: ignore[arg-type]
                    }
                    else
                    {
                        sampler = new SequentialSampler(dataset); // type: ignore[arg-type]
                    }
                }
            }

            if (batch_size is not null && batch_sampler is null)
            {
                // auto_collation without custom batch_sampler
                batch_sampler = new BatchSampler<dynamic>(sampler, batch_size ?? 1, drop_last);
            }

            this.batch_size = batch_size;
            this.drop_last = drop_last;
            this.sampler = sampler;
            this.batch_sampler = batch_sampler;
            this.generator = generator;

            if (collate_fn is null)
            {
                if (this._auto_collation)
                {
                    collate_fn = utils.collate.default_collate;
                }
                else
                {
                    collate_fn = utils.collate.default_convert;
                }
            }

            this.collate_fn = collate_fn;
            this.persistent_workers = persistent_workers;
            this.__initialized = true;
            this._IterableDataset_len_called = null;

            this._iterator = null;

            this.check_worker_number_rationality();
        }

        public void check_worker_number_rationality()
        {
            Func<int?, int, bool, string> _create_warning_msg = (num_worker_suggest, num_worker_created, cpuset_checked) =>
            {
                var suggested_max_worker_msg = num_worker_suggest is not null ?
                                                $"Our suggested max number of worker in current system is {num_worker_suggest}{(cpuset_checked ? "" : " (`cpuset` is not taken into account)")}, which is smaller " +
                                               "than what this DataLoader is going to create."
                                               : "DataLoader is not able to compute a suggested max number of worker in current system.";

                var warn_msg = $"This DataLoader will create {num_worker_created} worker processes in total. {suggested_max_worker_msg} " +
                               "Please be aware that excessive worker creation might get DataLoader running slow or even freeze, " +
                               "lower the worker number to avoid potential slowness/freeze if necessary.";

                return warn_msg;
            };

            if (this.num_workers == 0 || this.num_workers == 0)
            {
                return;
            }

            // try to compute a suggested max number of worker based on system's resource
            int? max_num_worker_suggest = 1; //  torch._utils.cpu_count(); ////to do;
            var cpuset_checked = Environment.GetEnvironmentVariable("sched_getaffinity") is not null;

            if (max_num_worker_suggest is null || this.num_workers > max_num_worker_suggest)
            {
                LogHelper.LogWarnning(_create_warning_msg(max_num_worker_suggest.Value, this.num_workers, cpuset_checked));
            }
        }

        public BaseDataLoaderIter get_iterator()
        {
            if (this.num_workers == 0)
            {
                return new SingleProcessDataLoaderIter(this);
            }
            else
            {
                this.check_worker_number_rationality();

                return new MultiProcessingDataLoaderIter(this);
            }
        }

        public BaseDataLoaderIter iter()
        {
            // When using a single worker the returned iterator should be
            // created every time to avoid resetting its state
            // However, in the case of a multiple workers iterator
            // the iterator is only created once in the lifetime of the
            // DataLoader object so that workers can be reused
            if (this.persistent_workers && this.num_workers > 0)
            { 
                if(this._iterator is null)
                {
                    this._iterator = this.get_iterator();
                }
                else
                {
                    this._iterator._reset(this);
                }

                return this._iterator;
            }
            else
            {
                return this.get_iterator();
            }
        }
    }
}
