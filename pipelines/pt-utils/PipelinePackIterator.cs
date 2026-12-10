using SharpUtility.Helper;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.Remoting;
using System.Text;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.Helper;
using static Tensorboard.CostGraphDef.Types;

namespace TransformersSharp.pipelines.pt_utils
{
    public class PipelinePackIterator : PipelineIterator
    {
        public PipelinePackIterator(torch_utils.data.DataLoader loader, Delegate infer, int? loader_batch_size = null, Dictionary<string, dynamic> kwargs = null) 
               : base(loader, infer, loader_batch_size, kwargs)
        {
        }

        public override PipelineIterator iter()
        {
            this.iterator = (this.loader as torch_utils.data.DataLoader).iter();

            return this;
        }

        public override dynamic next()
        {
            // Extremely similar to PipelineIterator in its unpacking mechanism
            // BUT, we have an extra required item which is the presence of `is_last`
            // That is because everything is flattened by `PipelineChunkIterator` we
            // need to keep track of how to regroup here in the original `process`
            // boundaries so that `process` and `postprocess` see the same data.
            //
            // This iterator accumulates items (possibly while unbatching) until it
            // its a `is_last` and then just passes it on to the caller.

            var is_last = false;

            var accumulator = new List<dynamic>();

            if (this._loader_batch_index is not null && this._loader_batch_index < this.loader_batch_size)
            {
                while (this._loader_batch_index < this.loader_batch_size)
                {
                    var item = this.loader_batch_item();
                    is_last = item.pop("is_last");

                    accumulator.Add(item);

                    if(is_last)
                    {
                        return accumulator;
                    }
                }
            }

            while(!is_last)
            {
                var processed = this.infer.DynamicInvoke(this.iterator.next(), this.kwargs);

                if(this.loader_batch_size is not null)
                {
                    dynamic first_tensor = null;

                    if (processed is torch.Tensor)
                    {
                        first_tensor = processed;
                    }
                    else
                    {
                        string key = processed.Keys.FirstOrDefault();

                        first_tensor = processed[key];
                    }

                    int observed_batch_size = 0;

                    if (ObjectHelper.IsList(first_tensor))
                    {
                        observed_batch_size = LengthHelper.GetLength(first_tensor);
                    }
                    else
                    {
                        observed_batch_size = (int)first_tensor.shape[0];
                    }

                    if(observed_batch_size> 0 && observed_batch_size < this.loader_batch_size)
                    {
                        // could be last batch so we can't unroll as many
                        // elements.
                        this.loader_batch_size = observed_batch_size;
                    }

                    this._loader_batch_data = processed;
                    this._loader_batch_index = 0;

                    while(this._loader_batch_index < this.loader_batch_size)
                    {
                        var item = this.loader_batch_item();
                        is_last = item.pop("is_last");

                        accumulator.Add(item);

                        if(is_last)
                        {
                            return accumulator;
                        }
                    }
                }
                else
                {
                    var item = processed;
                    is_last = item.pop("is_last");

                    accumulator.Add(item);
                }               
            }

            return accumulator;
        }
    }
}
