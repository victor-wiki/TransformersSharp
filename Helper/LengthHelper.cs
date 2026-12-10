using NumSharp;
using SharpUtility.Helper;
using System.Runtime.CompilerServices;

namespace TransformersSharp.Helper
{
    public class LengthHelper
    {
        public static int GetLength(dynamic obj)
        {
            if(obj is null)
            {
                return 0;
            }

            if (ObjectHelper.IsList(obj))
            {
                return obj.Count;
            }
            else if (ObjectHelper.IsTuple(obj))
            {
                return (obj as ITuple).Length;
            }
            else if(obj is NDArray nd)
            {
                return GetNDArrayLength(nd);
            }
            else if(obj is Array array)
            {
                return array.Length;
            }
            else if(ObjectHelper.IsDictionary(obj))
            {
                return obj.Keys.Count;
            }
            else if(obj is string str)
            {
                return str.Length;
            }
            else if(obj is char)
            {
                return 1;
            }

            return 0;
        }

        public static int GetNDArrayLength(object obj)
        {
            if(obj is null)
            {
                return 0;
            }

            return GetNDArrayLength(obj as NDArray);
        }

        public static int GetNDArrayLength(NDArray array)
        {
            return array is null ? 0 : (int)array.__len__();
        }
    }
}
