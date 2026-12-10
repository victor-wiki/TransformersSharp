using System;
using System.Collections.Generic;
using System.Text;

namespace TransformersSharp.torch_utils.data.sampler
{
    public class InfiniteConstantSampler<T> : Sampler<T>
    {
        public override IEnumerator<T> GetEnumerator()
        {
            while(true)
            {
                yield return default(T);
            }            
        }
    }
}
