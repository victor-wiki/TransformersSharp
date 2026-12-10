using NumSharp;
using SharpUtility.Helper;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.Extension;
using TransformersSharp.torch_utils.data.sampler;
using static Tensorboard.CostGraphDef.Types;

namespace TransformersSharp.torch_utils.data
{
    public class BaseDataLoaderIter
    {
        protected Dataset<dynamic> _dataset;
        protected long? _shared_seed;
        private dynamic _pg;
        protected DatasetKind _dataset_kind;
        private dynamic _IterableDataset_len_called;
        protected bool _auto_collation;
        protected bool _drop_last;
        private ISampler<dynamic> _index_sampler;
        protected int _num_workers;
        protected int _world_size;
        protected int _rank;
        protected bool _pin_memory;
        private string _pin_memory_device;
        protected float _timeout;
        protected Delegate _collate_fn;
        protected IEnumerator<dynamic> _sampler_iter;
        private long _base_seed;
        private bool _persistent_workers;
        private int _num_yielded;
        private string _profile_name;


        public BaseDataLoaderIter(DataLoader loader)
        {
            this._dataset = loader.dataset;
            this._shared_seed = null;
            this._pg = null;

            ////to do: IterDataPipe

            this._dataset_kind = loader._dataset_kind;
            this._IterableDataset_len_called = loader._IterableDataset_len_called;
            this._auto_collation = loader._auto_collation;
            this._drop_last = loader.drop_last;
            this._index_sampler = loader._index_sampler;
            this._num_workers = loader.num_workers;
            var (ws, rank) = data.Utils._get_distributed_settings();
            this._world_size = ws;
            this._rank = rank;

            if (loader.pin_memory && !string.IsNullOrEmpty(loader.pin_memory_device))
            {
                LogHelper.LogWarnning("pin_memory_device is deprecated, the current accelerator will be used as the device," +
                    $"ignore pin_memory_device='{loader.pin_memory_device}'.");
            }

            string warn_msg = null;

            if (loader.pin_memory /*&& ! torch.accelerator.is_available()*/) ////to do
            {
                warn_msg = "'pin_memory' argument is set as true but no accelerator is found, " +
                                      "then device pinned memory won't be used.";

                LogHelper.LogWarnning(warn_msg);
            }

            // Enabling pin_memory in _BaseDataLoaderIter to support identical
            // behavior in forked implementations using _BaseDataLoaderIter.
            this._pin_memory = loader.pin_memory /*&& torch.accelerator.is_available()*/; ////to do

            // Set pin memory device based on the current accelerator.
            dynamic acc = null; // torch.accelerator.current_accelerator(); ////to do
            this._pin_memory_device = this._pin_memory && acc is not null ? acc?.type : null;

            // Currently, pin_memory would raise error on the MPS backend (see
            // https://github.com/pytorch/pytorch/issues/86060), so forcibly
            // disable pin_memory on MPS. Remove this restriction once pinned
            // memory allocation for MPS is fixed.
            if (this._pin_memory_device == "mps")
            {
                this._pin_memory = false;

                warn_msg = "'pin_memory' argument is set as true but not supported on MPS now, " +
                           "device pinned memory won't be used.";

                LogHelper.LogWarnning(warn_msg);
            }

            this._timeout = loader.timeout;
            this._collate_fn = loader.collate_fn;
            this._sampler_iter = this._index_sampler.GetEnumerator();
            this._base_seed = torch.empty([], dtype: torch.int64).random_(0, 1, generator: loader.generator).item<long>();
            this._persistent_workers = loader.persistent_workers;
            this._num_yielded = 0;
            this._profile_name = $"enumerate(DataLoader)#{this.GetName()}.__next__";
        }

        internal void _reset(DataLoader loader, bool first_iter = false)
        {
            this._sampler_iter = this._index_sampler.GetEnumerator();
            this._num_yielded = 0;
            this._IterableDataset_len_called = loader._IterableDataset_len_called;

            if(this._dataset is IterDataPipe)
            {
                this._shared_seed = _share_dist_seed(loader.generator, this._pg);
                var shared_rng = new torch.Generator();

                shared_rng.manual_seed(this._shared_seed.Value);

                this._dataset =torch_utils.data.graph_settings.apply_random_seed(this._dataset, shared_rng);
            }
        }

        private long _share_dist_seed(torch.Generator generator, dynamic pg)
        {
            var _shared_seed = torch.empty([], dtype: torch.int64).random_(0, 1, generator: generator);

            ////to do: ProcessGroup

            return _shared_seed.item<long>();
        }

        public virtual dynamic next()
        {
            if(this._sampler_iter is null)
            {
                // TODO(https://github.com/pytorch/pytorch/issues/76750)
                this._reset(null); // type: ignore[call-arg]
            }

            var data = this._next_data();

            this._num_yielded += 1;

            if(this._dataset_kind == DatasetKind.Iterable
                && this._IterableDataset_len_called is not null
                && this._num_yielded > this._IterableDataset_len_called)
            {
                string warn_msg = $"Length of IterableDataset {this._dataset} was reported to be {this._IterableDataset_len_called}" +
                                  $"(when accessing len(dataloader)), but {this._num_yielded} samples have been fetched. ";

                if(this._num_workers > 0)
                {
                    warn_msg += "For multiprocessing data-loading, this could be caused by not properly configuring the " +
                        "IterableDataset replica at each worker. Please see " +
                        "https://pytorch.org/docs/stable/data.html#torch.utils.data.IterableDataset for examples.";
                }

                LogHelper.LogWarnning(warn_msg);
            }

            return data;
        }

        protected virtual dynamic _next_data()
        {
            throw new NotImplementedException();
        }
    }
}
