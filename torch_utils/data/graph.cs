namespace TransformersSharp.torch_utils.data
{
    public class graph
    {
        /// <summary>
        /// Traverse the DataPipes and their attributes to extract the DataPipe graph.
        /// </summary>
        /// <param name="datapipe"></param>
        public static Dictionary<int, dynamic> traverse_dps(Dataset<dynamic> datapipe)
        {
            var cache = new HashSet<int>();

            return _traverse_helper(datapipe, only_datapipe: true, cache: cache);
        }

        private static Dictionary<int, dynamic> _traverse_helper(Dataset<dynamic> datapipe, bool only_datapipe, HashSet<int> cache)
        {
            return null; ////to do
        }
    }
}
