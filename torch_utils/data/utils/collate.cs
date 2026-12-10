using NumSharp;
using TorchSharp;
using RuntimeError = PyException.common.RuntimeError;

namespace TransformersSharp.torch_utils.data.utils
{
    public class collate
    {
        public static Dictionary<Type, Delegate> default_collate_fn_map = new Dictionary<Type, Delegate>()
        {
            {typeof(torch.Tensor), collate_tensor_fn }
        };

        public static dynamic collate_tensor_fn(dynamic batch, Dictionary<Type, Delegate>  collate_fn_map = null)
        {
            var elem = batch[0];

            dynamic @out = null;

            if(elem.is_nested)
            {
                throw new RuntimeError("Batches of nested tensors are not currently supported by the default collate_fn; " +
                    "please provide a custom collate_fn to handle them appropriately.");
            }

            ////to do

            return null; ////to do
        }

        /// <summary>
        /// Take in a batch of data and put the elements within the batch into a tensor with an additional outer dimension - batch size.
        /// </summary>
        /// <param name="batch"></param>
        /// <returns></returns>
        public static dynamic default_collate(dynamic batch)
        {
            return _collate(batch, collate_fn_map: default_collate_fn_map);
        }

        /// <summary>
        /// Convert each NumPy array element into a :class:`torch.Tensor`.
        /// </summary>
        /// <param name="data"></param>
        /// <returns></returns>
        public static dynamic default_convert(dynamic data)
        {
            if(data is torch.Tensor)
            {
                return data;
            }
            else if(data is NDArray || data is string)
            {
                if(data is NDArray)
                {
                    return data;
                }
            }

            throw new NotImplementedException();           
        }

        /// <summary>
        ///  General collate function that handles collection type of element within each batch.
        /// </summary>
        /// <param name="batch"></param>
        /// <param name="collate_fn_map"></param>
        /// <returns></returns>
        internal static dynamic _collate(dynamic batch, Dictionary<Type, Delegate> collate_fn_map)
        {
            return null; ////to do
        }
    }
}
