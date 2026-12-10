using System;
using System.Collections.Generic;
using System.Text;
using TransformersSharp.models.auto.auto_factory;

namespace TransformersSharp.models.auto.modeling_auto
{
    public class AutoModelForZeroShotImageClassification:BaseAutoModelClass
    {
        internal override LazyAutoMapping _model_mapping => modeling_auto.Utils.MODEL_FOR_ZERO_SHOT_IMAGE_CLASSIFICATION_MAPPING;
    }
}
