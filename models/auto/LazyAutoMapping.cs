using PyException.common;
using TorchSharp.Modules;
using TransformersSharp.configuration_utils;

namespace TransformersSharp.models.auto
{
    public class LazyAutoMapping
    {
        private OrderedDictionary<string, string> _config_mapping = new OrderedDictionary<string, string>();
        public OrderedDictionary<string, string> extra_content = new OrderedDictionary<string, string>();
        private OrderedDictionary<string, dynamic> _model_mapping = new OrderedDictionary<string, dynamic>();
        private OrderedDictionary<string, string> _reverse_config_mapping = new OrderedDictionary<string, string>();
        private OrderedDictionary<string, string> _modules = new OrderedDictionary<string, string>();

        public LazyAutoMapping(OrderedDictionary<string, string> config_mapping, OrderedDictionary<string, dynamic> model_mapping)
        {
            this._config_mapping = config_mapping;

            foreach (var kv in config_mapping)
            {
                this._reverse_config_mapping[kv.Value] = kv.Key;
            }

            this._model_mapping = model_mapping;
            //this._model_mapping._model_mapping = this; ////to do     
        }

        public string[] keys => Enumerable.Concat(this._model_mapping.Keys, this._config_mapping.Keys).ToArray();

        public Type getitem(string key)
        {
            if (this.extra_content.ContainsKey(key))
            {
                return Type.GetType(this.extra_content[key]);
            }

            var model_type = this._reverse_config_mapping[key];

            string model_name = null;

            if (this._model_mapping.ContainsKey(model_type))
            {
                model_name = this._model_mapping[model_type];

                return this._load_attr_from_module(model_type, model_name);
            }

            // Maybe there was several model types associated with this config.
            var model_types = this._config_mapping.Where(item => item.Value == key).Select(item => item.Key).ToList();

            foreach (var mtype in model_types)
            {
                if (this._model_mapping.ContainsKey(mtype))
                {
                    model_name = this._model_mapping[mtype];

                    return this._load_attr_from_module(mtype, model_name);
                }
            }

            throw new KeyNotFoundException(key.ToString());
        }

        public bool contains(string key)
        {
            if (this.extra_content.ContainsKey(key))
            {
                return true;
            }

            if (!this._reverse_config_mapping.ContainsKey(key))
            {
                return false;
            }

            var model_type = this._reverse_config_mapping[key];

            return this._model_mapping.ContainsKey(model_type);
        }

        private Type _load_attr_from_module(string model_type, string attr)
        {
            string module_name = ConfigurationUtils.model_type_to_module_name(model_type);

            return Type.GetType($"{Initor.ROOT_NAMESPACE}.models.{module_name}.{attr}");
        }

        public void register(string key, string value, bool exist_ok = false)
        {
            if (this._reverse_config_mapping.ContainsKey(key))
            {
                var model_type = this._reverse_config_mapping[key];

                if (this._model_mapping.ContainsKey(model_type) && !exist_ok)
                {
                    throw new ValueError($"'{key}' is already used by a Transformers model.");
                }
            }

            // Some remote code may simply register a new custom model/processor/..., while using a native Transformers config. In such
            // cases, we should skip registering, as we will otherwise always remap the native config to the custom model/processor/... in
            // the same session, even if `trust_remote_code=False` is specified by the user (in which case we should use the native
            // Transformers model/processor/... corresponding to the config)
            // This is because remote/native is indistinguisable from the config class only in such cases, as they both use the same class - then
            // `from_pretrained`/`from_config` are responsible to grab the correct class depending on whether `trust_remote_code` is True/False
            if (key.StartsWith(Initor.ROOT_NAMESPACE))
            {
                return;
            }

            //Register the new mapping (this will always take precedence in __getattr__ and __contains__ compared to base mapping)
            this.extra_content[key] = value;
        }
    }
}
