using NumSharp;
using SharpUtility.Helper;
using System.Collections;
using TorchSharp;

namespace TransformersSharp.Helper
{
    public class TorchHelper
    {
        public static Array GetArray(torch.Tensor tensor)
        {
            var list = tensor.tolist();
            var arrayList = tensor.tolist() as ArrayList;

            if (arrayList.Count > 0)
            {
                var dtype = tensor.dtype;

                if (dtype == torch.ScalarType.Float32 || dtype == torch.ScalarType.Float16)
                {
                    return GetFloatArray(list);
                }
                else if (dtype == torch.ScalarType.Int32)
                {
                    return GetInt32Array(list);
                }
                else if (dtype == torch.ScalarType.Int64)
                {
                    return GetInt64Array(list);
                }
                else
                {
                    throw new NotImplementedException();
                }
            }

            return Array.Empty<int>();
        }

        public static Array GetArray(NDArray array)
        {
            var type = array.dtype;

            if (type == typeof(int))
            {
                return array.ToArray<Int32>();
            }
            else if (type == typeof(long))
            {
                return array.ToArray<Int64>();
            }
            else if (type == typeof(float))
            {
                return array.ToArray<float>();
            }
            else if (type == typeof(bool))
            {
                return array.ToArray<bool>();
            }

            throw new NotFiniteNumberException();
        }

        public static Int32[] GetInt32Array(object obj)
        {
            if (obj is List<object> list)
            {
                return list.Select(item => (int)item).ToArray();
            }

            return GetScalars(obj).Select(item => item.ToInt32()).ToArray();
        }

        public static Int64[] GetInt64Array(object obj)
        {
            if (obj is List<object> list)
            {
                return list.Select(item => (long)item).ToArray();
            }

            return GetScalars(obj).Select(item => item.ToInt64()).ToArray();
        }

        public static float[] GetFloatArray(object obj)
        {
            if (obj is List<object> list)
            {
                return list.Select(item => (float)item).ToArray();
            }

            return GetScalars(obj).Select(item => item.ToSingle()).ToArray();
        }

        private static Scalar[] GetScalars(object obj)
        {
            return (obj as ArrayList).ToArray().Select(item => item as Scalar).ToArray();
        }

        public static T[,] Get2DimensonArray<T>(NDArray array) where T : unmanaged
        {
            var shape = array.shape;

            T[,] result = new T[shape[0], shape[1]];

            for (int i = 0; i < result.GetLength(0); i++)
            {
                for (int j = 0; j < result.GetLength(1); j++)
                {
                    result[i, j] = array[i][j].item<T>();
                }
            }

            return result;
        }

        public static T[,] Get2DimensonArray<T>(torch.Tensor tensor)
        {
            var obj = tensor.tolist();

            List<List<T>> result = new List<List<T>>();

            ArrayList arrayList = obj as ArrayList;

            foreach (var item in arrayList)
            {
                var subArrayList = item as ArrayList;

                List<T> subList = new List<T>();

                foreach (Scalar subItem in subArrayList)
                {
                    dynamic value = null;

                    if (typeof(T) == typeof(float))
                    {
                        value = subItem.ToSingle();
                    }
                    else if (typeof(T) == typeof(double))
                    {
                        value = subItem.ToDouble();
                    }
                    else if (typeof(T) == typeof(Int32))
                    {
                        value = subItem.ToInt32();
                    }
                    else if (typeof(T) == typeof(Int64))
                    {
                        value = subItem.ToInt64();
                    }
                    else if (typeof(T) == typeof(bool))
                    {
                        value = subItem.ToBoolean();
                    }
                    else if (typeof(T) == typeof(byte))
                    {
                        value = subItem.ToByte();
                    }
                    else
                    {
                        value = subItem.ToString();
                    }

                    subList.Add(value);
                }

                result.Add(subList);
            }

            return ArrayHelper.ToRectangular<T>(result.Select(item => item.ToArray()).ToArray());
        }
    }
}
