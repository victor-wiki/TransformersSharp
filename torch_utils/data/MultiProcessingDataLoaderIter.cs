using System;
using System.Collections.Generic;
using System.Text;

namespace TransformersSharp.torch_utils.data
{
    /// <summary>
    /// Iterates once over the DataLoader's dataset, as specified by the sampler.
    /// </summary>
    /// <typeparam name="T"></typeparam>
    public class MultiProcessingDataLoaderIter : BaseDataLoaderIter
    {
        public MultiProcessingDataLoaderIter(DataLoader loader) : base(loader)
        {
        }
    }
}
