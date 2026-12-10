using TransformersSharp.modeling_outputs;

namespace TransformersSharp.Extension
{
    public static class ModelOutputExtension
    {
        public static T get<T>(this ModelOutput dict, string key, T defaultValue = default(T))
        {
            return dict?.GetValueOrDefault(key, defaultValue);
        }

        public static ModelOutput update<T>(this ModelOutput target, OrderedDictionary<string, T> source)
        {
            foreach (var item in source)
            {
                target[item.Key] = item.Value;
            }

            return target;
        }

        public static T pop<T>(this ModelOutput dict, string key, T defaultValue = default(T))
        {
            T value = dict.GetValueOrDefault(key, defaultValue);

            if (dict.ContainsKey(key))
            {
                dict.Remove(key);
            }

            return value;
        }
    }
}
