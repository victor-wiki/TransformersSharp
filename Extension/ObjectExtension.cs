using SharpUtility.Helper;
using System.Reflection;
using TorchSharp;
using TransformersSharp.torch_utils;

namespace TransformersSharp.Extension
{
    public static class ObjectExtension
    {
        public static T getattr<T>(this object obj, string name, T defaultValue = default(T))
        {
            if ((name == "original0" || name == "original1") && obj is ParametrizationList<WeightNorm> pl)
            {
                return (T)(pl.get_parameter(name) as dynamic) ?? defaultValue;
            }
            else if((name == "weight") && obj is ParametrizedConv1d conv1D)
            {
                return (T)(conv1D.get_weight() as dynamic) ?? defaultValue;
            }
            else
            {
                if (ObjectHelper.HasProperty(obj, name))
                {
                    var result = ObjectHelper.GetPropertyValue(obj, name, defaultValue);

                    return result is not null? (T)result: default(T);
                }
                else if (ObjectHelper.HasField(obj, name))
                {
                    var result = ObjectHelper.GetFieldValue(obj, name, defaultValue);

                    return (T)result;
                }
            }

            return defaultValue;
        }

        public static bool hasattr(this object obj, string name)
        {
            return ObjectHelper.HasProperty(obj, name) || ObjectHelper.HasField(obj, name);
        }

        public static void setattr(this object obj, string name, object value)
        {
            if(name == "weight" && obj is ParametrizedConv1d conv1D)
            {
                conv1D.set_weight(value as torch.Tensor);
            }
            else
            {
                if (ObjectHelper.HasProperty(obj, name))
                {
                    ObjectHelper.SetPropertyValue(obj, name, value);
                }
                else if (ObjectHelper.HasField(obj, name))
                {
                    ObjectHelper.SetFieldValue(obj, name, value);
                }
            }            
        }

        public static List<PropertyInfo> get_attributes(this object obj)
        {
            return ObjectHelper.GetProperties(obj);
        }

        public static bool IsListOrTuple(this object obj)
        {
            return ObjectHelper.IsListOrTuple(obj);
        }

        public static string GetName(this object obj)
        {
            if (obj is null)
            {
                return null;
            }

            return obj.GetType().Name;
        }

        public static IEnumerable<T> Repeat<T>(this T obj, int count)
        {
            return Enumerable.Repeat(obj, count).ToList<T>();
        }
    }
}
