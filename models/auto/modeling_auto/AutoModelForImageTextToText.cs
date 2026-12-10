using System;
using System.Collections.Generic;
using System.Text;
using TransformersSharp.models.auto.auto_factory;

namespace TransformersSharp.models.auto.modeling_auto
{
    public class AutoModelForImageTextToText:BaseAutoModelClass
    {
		internal override LazyAutoMapping _model_mapping => modeling_auto.Utils.MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING;

        public override async Task<dynamic> from_pretrained(string pretrained_model_name_or_path, List<dynamic> model_args = null, Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            kwargs["cls"] = this.GetType();

            return await base.from_pretrained(pretrained_model_name_or_path, model_args, kwargs);
        }
    }
}
