using TransformersSharp.models.auto.auto_factory;

namespace TransformersSharp.models.auto.modeling_auto
{
    public class AutoModelForCausalLM:BaseAutoModelClass
    {
		internal override LazyAutoMapping _model_mapping => modeling_auto.Utils.MODEL_FOR_CAUSAL_LM_MAPPING;

        public override async Task<dynamic> from_pretrained(string pretrained_model_name_or_path, List<dynamic> model_args = null, Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            kwargs["cls"] = this.GetType();

            return await base.from_pretrained(pretrained_model_name_or_path, model_args, kwargs);
        }
    }
}
