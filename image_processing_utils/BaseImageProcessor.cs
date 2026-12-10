using System;
using System.Collections.Generic;
using System.Text;
using TransformersSharp.image_processing_base;

namespace TransformersSharp.image_processing_utils
{
    /// <summary>
    /// Base class for image processors with an inheritance-based backend architecture.
    /// 
    /// This class defines the preprocessing pipeline: kwargs validation, input preparation, and dispatching to the
    /// backend's `_preprocess` method. Backend subclasses (`TorchvisionBackend`, `PilBackend`) inherit from this class
    /// and implement the actual image operations(resize, crop, rescale, normalize, etc.). Model-specific image
    /// processors then inherit from the appropriate backend class.
    /// </summary>
    public class BaseImageProcessor: ImageProcessingMixin
    {

    }
}
