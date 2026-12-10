using System;
using System.Collections;
using System.Collections.Generic;
using System.Text;

namespace TransformersSharp.torch_utils.data.sampler
{
    public abstract class Sampler<T> : ISampler<T>
    {
        public Sampler() { }

        public virtual int len { get; }

        public abstract IEnumerator<T> GetEnumerator();

        IEnumerator IEnumerable.GetEnumerator()
        {
            return GetEnumerator();
        }
    }
}
