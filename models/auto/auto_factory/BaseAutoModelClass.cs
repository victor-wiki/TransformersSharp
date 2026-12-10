using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;
using TransformersSharp.configuration_utils;
using TransformersSharp.Extension;
using TransformersSharp.modeling_utils;
using TransformersSharp.quantization_config;
using TransformersSharp.utils;

namespace TransformersSharp.models.auto.auto_factory
{
    /// <summary>
    /// Base class for auto models.
    /// </summary>
    public class BaseAutoModelClass
    {
        internal virtual LazyAutoMapping _model_mapping { get; }

        public BaseAutoModelClass() { }        

        public virtual async Task<dynamic> from_pretrained(string pretrained_model_name_or_path, List<dynamic> model_args = null, Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            PreTrainedConfig config = kwargs.pop<object>("config", null) as PreTrainedConfig;
            bool? trust_remote_code = kwargs.get<bool?>("trust_remote_code", null);
            kwargs["_from_auto"] = true;
            string[] hub_kwargs_names = [
                    "cache_dir",
                    "force_download",
                    "local_files_only",
                    "proxies",
                    "revision",
                    "subfolder",
                    "token"];

            var hub_kwargs = hub_kwargs_names.Where(name => kwargs.ContainsKey(name)).ToDictionary(name => name, name => kwargs.pop(name));
            var code_revision = kwargs.pop("code_revision", null);
            var commit_hash = kwargs.pop("_commit_hash", null);
            Dictionary<string, dynamic> adapter_kwargs = kwargs.pop("adapter_kwargs", null);
            var token = hub_kwargs.pop("token", null);

            if (token is not null)
            {
                hub_kwargs["token"] = token;
            }

            if (commit_hash is null)
            {
                if (!(config is PreTrainedConfig))
                {
                    // We make a call to the config file first (which may be absent) to get the commit hash as soon as possible
                    var resolved_config_file = await hub.cached_file(pretrained_model_name_or_path,
                    UtilsInitor.CONFIG_NAME,
                    _raise_exceptions_for_gated_repo: false,
                    _raise_exceptions_for_missing_entries: false,
                    _raise_exceptions_for_connection_errors: false,
                    kwargs: hub_kwargs.clone());

                    commit_hash = hub.extract_commit_hash(resolved_config_file, commit_hash);
                }
                else
                {
                    commit_hash = config.getattr<string>("_commit_hash", null);
                }
            }

            if (import_utils.is_peft_available())
            {
                adapter_kwargs ??= new Dictionary<string, dynamic>();

                adapter_kwargs = adapter_kwargs.clone();

                if (token is not null)
                {
                    adapter_kwargs["token"] = token;
                }

                var maybe_adapter_path = await peft_utils.find_adapter_config_file(pretrained_model_name_or_path, _commit_hash: commit_hash
                    , force_download: adapter_kwargs.get<bool>("force_download", false)
                    , local_files_only: adapter_kwargs.get<bool>("local_files_only", false)
                    , cache_dir: adapter_kwargs.get<string>("cache_dir")
                    , revision: adapter_kwargs.get<string>("revision")
                    , subfolder: adapter_kwargs.get<string>("subfolder"));

                if (maybe_adapter_path is not null)
                {
                    var adapter_config = FileHelper.ReadFileAsJson(maybe_adapter_path);

                    adapter_kwargs["_adapter_model_path"] = pretrained_model_name_or_path;

                    // Only override the model name/path if the current value doesn't point to a
                    // complete model with an embedded adapter so that local models with embedded
                    // adapters will load from the local base model rather than pull the base
                    // model named in the adapter's config from the hub.
                    if (!Path.Exists(pretrained_model_name_or_path) || !Path.Exists(Path.Combine(pretrained_model_name_or_path, UtilsInitor.CONFIG_NAME)))
                    {
                        pretrained_model_name_or_path = adapter_config["base_model_name_or_path"];
                    }
                }
            }

            var args = new Dictionary<string, dynamic>();

            if (!(config is PreTrainedConfig))
            {
                var kwargs_orig = kwargs.clone();

                // ensure not to pollute the config object with dtype="auto" - since it's
                // meaningless in the context of the config object - torch.dtype values are acceptable
                if (kwargs.get<dynamic>("torch_dtype") == "auto")
                {
                    kwargs.pop("torch_dtype");
                }

                if (kwargs.get<dynamic>("dtype")?.ToString() == "auto")
                {
                    kwargs.pop("dtype");
                }

                // to not overwrite the quantization_config if config has a quantization_config
                if (kwargs.get<dynamic>("quantization_config") is not null)
                {
                    kwargs.pop("quantization_config");
                }

                args["return_unused_kwargs"] = true;
                args["code_revision"] = code_revision;
                args["_commit_hash"] = commit_hash;
                args.update(hub_kwargs);
                args.update(kwargs);

                var result = await AutoConfig.from_pretrained(pretrained_model_name_or_path, kwargs: args.clone());

                config = ObjectHelper.IsTuple(result) ? result.Item1 : result;

                // A concrete dtype is absorbed into the config above and then dropped at the composite
                // `get_text_config()` swap, so re-inject the user's value as an explicit kwarg to force the model's
                // `from_pretrained` to honor it over the config's saved dtype (#46459).
                if (kwargs_orig.get<dynamic>("torch_dtype", null) is not null)
                {
                    kwargs["torch_dtype"] = kwargs_orig["torch_dtype"];
                }

                if (kwargs_orig.get<dynamic>("dtype", null) is not null)
                {
                    kwargs["dtype"] = kwargs_orig["dtype"];
                }

                if (kwargs_orig.get<dynamic>("quantization_config", null) is not null)
                {
                    kwargs["quantization_config"] = kwargs_orig["quantization_config"];
                }
            }

            Type cls = kwargs.get<Type>("cls", typeof(BaseAutoModelClass));

            var clsInstance = Activator.CreateInstance(cls) as BaseAutoModelClass;

            var has_remote_code = config.auto_map != null && config.auto_map.ContainsKey(cls.Name);
            var has_local_code = this._model_mapping != null && this._model_mapping.contains(config.GetName());
            var explicit_local_code = has_local_code && !((auto_factory.Utils._get_model_class(config, clsInstance._model_mapping) as Type).FullName.StartsWith(Initor.ROOT_NAMESPACE));

            string repo_id = null;
            string class_ref = null;
            string upstream_repo = null;

            if (has_remote_code)
            {
                class_ref = config.auto_map[clsInstance.GetName()];

                if (class_ref.Contains("--"))
                {
                    upstream_repo = class_ref.Split("--")[0];
                }
            }

            if (cls.Name == "AutoModelForSpeechSeq2Seq") ////xxxx
            {

            }

            trust_remote_code = dynamic_module_utils.resolve_trust_remote_code(trust_remote_code, config._name_or_path, has_local_code, has_remote_code, upstream_repo: upstream_repo);

            kwargs["trust_remote_code"] = trust_remote_code;

            // Set the adapter kwargs
            kwargs["adapter_kwargs"] = adapter_kwargs;

            args = new Dictionary<string, dynamic>() { { "config", config } };
            args.update(hub_kwargs);
            args.update(kwargs);

            if (has_remote_code && trust_remote_code is not null && !explicit_local_code)
            {
                kwargs["code_revision"] = code_revision;
                var model_class = await dynamic_module_utils.get_class_from_dynamic_module(class_ref, pretrained_model_name_or_path, kwargs: kwargs.clone());

                hub_kwargs.pop("code_revision", null);

                var model_class_instance = Activator.CreateInstance(model_class) as BaseAutoModelClass;

                clsInstance.register(config.GetName(), model_class_instance, exist_ok: true);
                //model_class_instance.register_for_auto_class(auto_class : cls); ////to do
                model_class = auto_factory.Utils.add_generation_mixin_to_remote_model(model_class);

                return model_class_instance.from_pretrained(pretrained_model_name_or_path, model_args: model_args, kwargs: args.clone());
            }
            else if (has_local_code)
            {
                var model_class = auto_factory.Utils._get_model_class(config, clsInstance._model_mapping);
                var text_config_class = config.sub_configs.GetValueOrDefault("text_config");

                // getattr avoids AttributeError, as registered remote-code model classes may lack config_class
                if (text_config_class is not null && model_class.getattr("config_class", null) == text_config_class)
                {
                    // TODO: Validate that copying the parent quantization config to the text sub-config preserves
                    // modules_to_not_convert and skip-module matching when composite-model module prefixes differ.
                    var parent_config = config;
                    config = config.get_text_config();

                    // Check both `quantization_config` being present and also not null,
                    // as a `config.json` can have `"quantization_config": null` in it
                    var parent_quant = parent_config.getattr<QuantizationConfigMixin>("quantization_config", null);

                    if (parent_quant is not null)
                    {
                        config.quantization_config = parent_quant;
                    }
                }

                args["cls"] = model_class;

                return await PreTrainedModel.from_pretrained(pretrained_model_name_or_path, model_args: model_args, config: config, kwargs: args.clone());
            }

            throw new ValueError($"Unrecognized configuration class {config.GetName()} for this kind of AutoModel: {cls.Name}.\n" +
                $"Model type should be one of {clsInstance._model_mapping.keys.ToFridenlyString()}.");
        }

        //public dynamic from_config(PreTrainedConfig config, Dictionary<string, dynamic> kwargs = null) ////to do
        //{
        //    kwargs ??= new Dictionary<string, dynamic>();

        //    Type cls = kwargs.get<Type>("cls", typeof(PreTrainedModel));

        //    var clsInstance = Activator.CreateInstance(cls);

        //    var trust_remote_code = kwargs.pop("trust_remote_code", null);
        //    var has_remote_code = config.hasattr("auto_map") && (config.getattr<Dictionary<string, dynamic>>("auto_map").ContainsKey(cls.Name));

        //    var _model_mapping = clsInstance.getattr<Dictionary<string, Type>>("_model_mapping");
        //    var has_local_code = _model_mapping.ContainsValue(config.GetType()); ////to do
        //    var explicit_local_code = has_local_code && !_get_model_class(config, _model_mapping)
        //}

        /// <summary>
        /// Register a new model for this class.
        /// </summary>
        /// <param name="config_class"></param>
        /// <param name="model_class"></param>
        /// <param name="exist_ok"></param>
        public void register(string config_class, BaseAutoModelClass model_class, bool exist_ok = false)
        {
            if (model_class.hasattr("config_class") && model_class.getattr<dynamic>("model_class").GetName() != config_class.GetName())
            {
                throw new ValueError("The model class you are passing has a `config_class` attribute that is not consistent with the " +
                    $"config class you passed (model has {model_class.getattr<dynamic>("model_class").GetName()} and you passed {config_class.GetName()}. Fix " +
                    "one of those so they match!");
            }

            model_class._model_mapping.register(config_class, model_class.GetName(), exist_ok: exist_ok);
        }
    }
}
