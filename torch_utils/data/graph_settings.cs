using TorchSharp;
using TransformersSharp.torch_utils.data.datapies.iter;

namespace TransformersSharp.torch_utils.data
{
    public class graph_settings
    {
        /// <summary>
        /// Traverse the graph of ``DataPipes`` to find random ``DataPipe`` with an API of ``set_seed``.
        /// 
        /// Then set the random seed based on the provided RNG to those ``DataPipe``.
        /// </summary>
        /// <param name="datapipe"></param>
        /// <param name="rng"></param>
        /// <returns></returns>
        public static Dataset<dynamic> apply_random_seed(Dataset<dynamic> datapipe, torch.Generator rng)
        {
            var graph = data.graph.traverse_dps(datapipe);

            return null; ////to to;
        }

        /// <summary>
        /// Apply dynamic sharding over the ``sharding_filter`` DataPipe that has a method ``apply_sharding``.
        /// 
        /// RuntimeError will be raised when multiple ``sharding_filter`` are presented in the same branch.
        /// </summary>
        /// <param name="datapipe"></param>
        /// <param name="num_of_instances"></param>
        /// <param name="instance_id"></param>
        /// <param name="sharding_group"></param>
        /// <returns></returns>
        public static Dataset<dynamic> apply_sharding(Dataset<dynamic> datapipe, int num_of_instances, int instance_id, SHARDING_PRIORITIES sharding_group = SHARDING_PRIORITIES.DEFAULT)
        {
            var graph = data.graph.traverse_dps(datapipe);

            return null; ////to do
        }

        /// <summary>
        /// Traverse the graph of ``DataPipes`` to find and set shuffle attribute.
        /// </summary>
        /// <param name="datapipe"></param>
        /// <param name="shuffle"></param>
        /// <returns></returns>
        public static Dataset<dynamic> apply_shuffle_settings(Dataset<dynamic> datapipe, bool? shuffle = null)
        {
            return null; ///to do
        }
    }
}
