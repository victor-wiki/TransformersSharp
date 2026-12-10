using NumSharp;
using SharpUtility.Helper;
using TorchSharp;
using TransformersSharp.Helper;
using TransformersSharp.modeling_outputs;
using TransformersSharp.torch_utils.data;


namespace TransformersSharp.pipelines.pt_utils
{
    public class PipelineIterator : IterableDataset
    {
        protected int? _loader_batch_index = null;
        protected dynamic _loader_batch_data { get; set; }

        public object loader { get; set; }
        public Delegate infer { get; set; }
        public int? loader_batch_size { get; set; }
        public Dictionary<string, dynamic> kwargs { get; set; }
        public override long Count => LengthHelper.GetLength(this.loader);
        public dynamic iterator { get; set; }

        public PipelineIterator(object loader, Delegate infer, int? loader_batch_size = null, Dictionary<string, dynamic> kwargs = null)
        {
            this.loader = loader;
            this.infer = infer;
            this.kwargs = kwargs;

            if (loader_batch_size == 1)
            {
                // Let's spare some time by deactivating altogether
                loader_batch_size = null;
            }

            this.loader_batch_size = loader_batch_size;

            // Internal bookkeeping
            this._loader_batch_index = null;
            this._loader_batch_data = null;
        }

        public override dynamic GetItem(long index)
        {
            var data = this.loader as List<dynamic>;

            if (data is not null && index<data.Count)
            {
                return data[(int)index];
            }

            return null;
        }

        public virtual PipelineIterator iter()
        {
            this.iterator = (this.loader as PipelineIterator).iter();

            return this;
        }

        public virtual dynamic next()
        {
            if (this._loader_batch_index is not null && this._loader_batch_index < this.loader_batch_size)
            {
                // We are currently unrolling a batch so we just need to return
                // the current item within a batch
                return this.loader_batch_item();
            }

            // We're out of items within a batch            
            var item = this.iterator.next();
            dynamic processed = this.infer.DynamicInvoke(EnumerableHelper.Concat([item], this.kwargs.Values)); ////to do

            // We now have a batch of "inferred things".
            if (this.loader_batch_size is not null)
            {
                dynamic first_tensor = null;

                // Try to infer the size of the batch
                if (processed is torch.Tensor)
                {
                    first_tensor = processed;
                }
                else if (ObjectHelper.IsListOrTuple(processed))
                {
                    first_tensor = processed[0];
                }
                else
                {
                    var key = processed.Keys.FirstOrDefault();
                    first_tensor = processed[key];
                }

                int observed_batch_size = 0;

                if (ObjectHelper.IsList(first_tensor))
                {
                    observed_batch_size = first_tensor.Count;
                }
                else
                {
                    observed_batch_size = first_tensor.shape[0];
                }

                if (observed_batch_size > 0 && observed_batch_size < this.loader_batch_size)
                {
                    // could be last batch so we can't unroll as many
                    // elements.
                    this.loader_batch_size = observed_batch_size;
                }

                // Setting internal index to unwrap the batch
                this._loader_batch_data = ObjectHelper.IsListOrTuple(processed) ? processed[0] : processed;
                this._loader_batch_index = 0;

                return this.loader_batch_item();
            }
            else
            {
                // We're not unrolling batches
                return processed;
            }
        }

        /// <summary>
        /// Return item located at `loader_batch_index` within the current `loader_batch_data`.
        /// </summary>
        /// <returns></returns>
        public dynamic loader_batch_item()
        {
            dynamic result = null;

            if (this._loader_batch_data is torch.Tensor tensor)
            {
                // Batch data is simple tensor, just fetch the slice
                result = tensor[this._loader_batch_index].unsqueeze(0);
            }
            else
            {
                // Batch data is assumed to be BaseModelOutput (or dict)
                var loader_batched = new Dictionary<string, dynamic>();

                foreach (var item in (this._loader_batch_data as Dictionary<string, dynamic>))
                {
                    var k = item.Key;
                    var element = item.Value;

                    if (element is ModelOutput mo)
                    {
                        // Convert ModelOutput to tuple first
                        List<dynamic> list = mo.to_tuple();

                        if (element[0] is torch.Tensor)
                        {
                            loader_batched[k] = list.Select(el => (el as torch.Tensor)[this._loader_batch_index].unsqueeze(0)).ToList();
                        }
                        else if (element[0] is NDArray)
                        {
                            loader_batched[k] = list.Select(el => np.expand_dims((el as NDArray)[this._loader_batch_index], 0)).ToList();
                        }

                        continue;
                    }

                    if (ArrayHelper.GetArray("hidden_states", "attentions").Contains(k) && ObjectHelper.IsListOrTuple(element))
                    {
                        // Those are stored as lists of tensors so need specific unbatching.
                        if (element[0] is torch.Tensor)
                        {
                            loader_batched[k] = (element as IEnumerable<torch.Tensor>).Select(el => el[this._loader_batch_index].unsqueeze(0)).ToList();
                        }
                        else if (element[0] is NDArray)
                        {
                            loader_batched[k] = (element as IEnumerable<NDArray>).Select(el => np.expand_dims(el[this._loader_batch_index], 0)).ToList();
                        }

                        continue;
                    }

                    if (k == "past_key_values")
                    {
                        continue;
                    }

                    if (element is null)
                    {
                        // This can happen for optional data that get passed around
                        loader_batched[k] = null;
                    }
                    else if (element[this._loader_batch_index] is torch.Tensor t)
                    {
                        // Take correct batch data, but make it looked like batch_size=1
                        // For compatibility with other methods within transformers

                        loader_batched[k] = t.unsqueeze(0);
                    }
                    else if (element[this._loader_batch_index] is NDArray arr)
                    {
                        // Take correct batch data, but make it looked like batch_size=1
                        // For compatibility with other methods within transformers
                        loader_batched[k] = np.expand_dims(arr, 0);
                    }
                    else
                    {
                        // This is typically a list, so no need to `unsqueeze`.
                        loader_batched[k] = element[this._loader_batch_index];
                    }
                }

                // Recreate the element by reusing the original class to make it look
                // batch_size=1
                result = Activator.CreateInstance(this._loader_batch_data.GetType(), new object[] { loader_batched }); ////to do
            }

            this._loader_batch_index += 1;

            return result;
        }
    }
}
