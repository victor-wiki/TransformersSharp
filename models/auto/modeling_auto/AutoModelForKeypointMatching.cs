using System;
using System.Collections.Generic;
using System.Text;
using TransformersSharp.models.auto.auto_factory;

namespace TransformersSharp.models.auto.modeling_auto
{
    public class AutoModelForKeypointMatching:BaseAutoModelClass
    {
		internal override LazyAutoMapping _model_mapping => modeling_auto.Utils.MODEL_FOR_KEYPOINT_MATCHING_MAPPING;
    }
}
