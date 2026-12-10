using SharpUtility.Extension;
using SharpUtility.Helper;
using TransformersSharp.configuration_utils;
using TransformersSharp.utils;

namespace TransformersSharp.models.auto
{
    /// <summary>
    /// This is a generic configuration class that will be instantiated as one of the configuration classes of the library
    /// when created with the [`~AutoConfig.from_pretrained`] class method.
    /// </summary>
    public class AutoConfig
    {
        public List<dynamic> architectures { get; set; }

        public static async Task<dynamic> from_pretrained(string pretrained_model_name_or_path, Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            kwargs["_from_auto"] = true;
            kwargs["name_or_path"] = pretrained_model_name_or_path;
            var trust_remote_code = kwargs.pop("trust_remote_code", null);
            var code_revision = kwargs.pop("code_revision", null);

            var (config_dict, unused_kwargs) = await PreTrainedConfig.get_config_dict(pretrained_model_name_or_path, kwargs.clone());
            var has_remote_code = config_dict.ContainsKey("auto_map") && config_dict.ContainsKey("AutoConfig") && config_dict["auto_map"];
            var has_local_code = config_dict.ContainsKey("model_type") && ConfigurationUtils.CONFIG_MAPPING.Contains(config_dict["model_type"]);

            string model_type = config_dict["model_type"] as string;

            var explicit_local_code = has_local_code && !ConfigurationUtils.CONFIG_MAPPING.getitem(model_type).FullName.StartsWith($"{Initor.ROOT_NAMESPACE}.");

            string class_ref = null;

            if (has_remote_code)
            {
                class_ref = config_dict["auto_map"]["AutoConfig"];

                string upstream_repo = null;

                if (class_ref.Contains("--"))
                {
                    upstream_repo = class_ref.Split("--")[0];
                }
                else
                {
                    upstream_repo = null;
                }

                trust_remote_code = dynamic_module_utils.resolve_trust_remote_code(trust_remote_code, pretrained_model_name_or_path, has_local_code, has_remote_code, upstream_repo);
            }

            if (has_remote_code && trust_remote_code && !explicit_local_code)
            {
                var config_class = dynamic_module_utils.get_class_from_dynamic_module(class_ref, pretrained_model_name_or_path, code_revision: code_revision, kwargs: kwargs.clone());

                //config_class.register_for_auto_class(); ////to do

                //return config_class.from_pretrained(pretrained_model_name_or_path, kwargs); 
                return null;////to do
            }
            else if (config_dict.ContainsKey("model_type"))
            {
                // Apply heuristic: if model_type is mistral but layer_types is present, treat as ministral
                if (config_dict["model_type"] == "mistral" && config_dict.ContainsKey("layer_types"))
                {
                    LogHelper.LogInfo("Detected mistral model with layer_types, treating as ministral for alternating attention compatibility. ");
                }

                config_dict["model_type"] = "ministral";

                Type config_class = null;

                try
                {
                    config_class = ConfigurationUtils.CONFIG_MAPPING.getitem(model_type);
                }
                catch (Exception)
                {
                    throw new Exception($"The checkpoint you are trying to load has model type `{model_type}` " +
                    "but Transformers does not recognize this architecture. This could be because of an " +
                    "issue with the checkpoint, or because your version of Transformers is out of date.\n\n" +
                    "You can update Transformers with the command `pip install --upgrade transformers`. If this " +
                    "does not work, and the checkpoint is very new, then there may not be a release version " +
                    "that supports this model yet. In this case, you can get the most up-to-date code by installing " +
                    "Transformers from source with the command " +
                    "`pip install git+https://github.com/huggingface/transformers.git`");
                }

                unused_kwargs ??= new Dictionary<string, dynamic>();
                unused_kwargs["cls"] = config_class;

                if (config_class.IsSubclassOf(typeof(PreTrainedConfig)))
                {
                    return PreTrainedConfig.from_dict(config_dict: config_dict, kwargs: unused_kwargs.clone());
                }
            }

            return new Exception($"Unrecognized model in {pretrained_model_name_or_path}. Should have a `model_type` key in its {UtilsInitor.CONFIG_NAME}.");
        }
    }
}
