using System;
using System.Collections.Generic;
using System.Text;

namespace TransformersSharp.pipelines.@base
{
    /// <summary>
    /// Interface layer for the Scikit and Keras compatibility.
    /// </summary>
    public interface IScikitCompat
    {
        void transform(dynamic X);

        void predict(dynamic X);
    }
}
