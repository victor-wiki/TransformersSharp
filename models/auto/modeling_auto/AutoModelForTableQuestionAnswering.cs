using System;
using System.Collections.Generic;
using System.Text;
using TransformersSharp.models.auto.auto_factory;

namespace TransformersSharp.models.auto.modeling_auto
{
    public class AutoModelForTableQuestionAnswering:BaseAutoModelClass
    {
		internal override LazyAutoMapping _model_mapping => modeling_auto.Utils.MODEL_FOR_TABLE_QUESTION_ANSWERING_MAPPING;
    }
}
