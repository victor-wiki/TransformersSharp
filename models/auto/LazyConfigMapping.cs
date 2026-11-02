using TransformersSharp.configuration_utils;

namespace TransformersSharp.models.auto
{
    /// <summary>
    /// A dictionary that lazily load its values when they are requested.
    /// </summary>
    public class LazyConfigMapping
    {
        private OrderedDictionary<string, string> _mapping = new OrderedDictionary<string, string>();
        private OrderedDictionary<string, Type> _extra_content = new OrderedDictionary<string, Type>();

        public LazyConfigMapping(OrderedDictionary<string, string> mapping)
        {
            this._mapping = mapping;
        }

        public Type getitem(string key)
        {
            if (this._extra_content.ContainsKey(key))
            {
                return _extra_content[key];
            }

            if (!this._mapping.ContainsKey(key))
            {
                throw new Exception($"Key not found: {key}");
            }

            var value = this._mapping[key];
            string module_name = ConfigurationUtils.model_type_to_module_name(key);

            return Type.GetType($"{Initor.ROOT_NAMESPACE}.models.{module_name}.{value}");
        }

        public bool Contains(string key)
        {
            return this._mapping.ContainsKey(key) || this._extra_content.ContainsKey(key);
        }
    }
}
