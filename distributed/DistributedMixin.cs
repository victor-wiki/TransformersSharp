using Newtonsoft.Json;
using PyException.common;
using SharpUtility.Helper;
using TransformersSharp.configuration_utils;
using TransformersSharp.modeling_utils;

namespace TransformersSharp.distributed
{
    /// <summary>
    /// Distributed orchestration and save/load hooks for [`PreTrainedModel`].
    /// </summary>
    public class DistributedMixin
    {
        public static (DistributedConfig distributed_config, object device_mesh, object device_map) prepare_distribute_model(dynamic distributed_config, string device_mesh = null, Dictionary<string, dynamic> device_map = null)
        {
            if (distributed_config is null)
            {
                return (null, device_map, device_mesh);
            }

            if (ObjectHelper.IsDictionary(distributed_config))
            {
                distributed_config = JsonConvert.DeserializeObject<DistributedConfig>(JsonConvert.SerializeObject(distributed_config));
            }

            if (distributed_config.tp_size > 1 || distributed_config.fsdp_size > 1)
            {
                Utils.ensure_torch_distributed();
            }

            var world_size = Utils.get_torch_distributed_world_size();

            if (distributed_config.tp_size * distributed_config.fsdp_size != world_size)
            {
                throw new RuntimeError($"tp_size ({distributed_config.tp_size}) * fsdp_size ({distributed_config.fsdp_size}) " +
                    $"is not equal to world_size ({world_size})");
            }

            if (distributed_config.tp_size > 1)
            {
                if (distributed_config.tp_plan is null)
                {
                    distributed_config.tp_plan = "auto";
                }

                var result = Utils.initialize_tensor_parallelism(distributed_config.tp_plan,
                                                tp_size: distributed_config.tp_size,
                                                device_mesh: device_mesh,
                                                device_map: device_map);

                device_map = result.Item1;
                device_mesh = result.Item2;
            }
            else if (distributed_config.fsdp_size > 1)
            {
                //device_map, device_mesh = initialize_fully_sharded_data_parallelism(distributed_config); ////to do
            }
            else if (distributed_config.pp_size > 1)
            {
                //device_map, device_mesh = initialize_pipeline_parallelism(distributed_config); ////to do
            }

            return (distributed_config, device_map, device_mesh);
        }

        /// <summary>
        /// Apply TP or FSDP2 after model init, before weight loading.
        /// </summary>
        /// <param name="cls"></param>
        /// <param name="model"></param>
        /// <param name="config"></param>
        /// <param name="device_mesh"></param>
        /// <returns></returns>
        public static PreTrainedModel maybe_distribute_model(Type cls, PreTrainedModel model, DistributedConfig distributed_config, string device_mesh)
        {
            if (device_mesh is not null) ////to do
            {
                //model.config.distributed_config = distributed_config;
                //model._device_mesh = device_mesh;
                //model._tp_size = distributed_config.tp_size;

                //if(distributed_config.tp_size > 1)
                //{
                //    var tp_mesh = device_mesh.ndim > 1 ? device_mesh["tp"] : device_mesh;

                //    if(ObjectHelper.IsDictionary(distributed_config.tp_plan))
                //    {
                //        model.tp_plan = distributed_config.tp_plan;
                //    }

                //    model = apply_tensor_parallelism(model, tp_mesh);
                //}
                //else if(distributed_config.fsdp_size > 1)
                //{
                //    var fsdp_mesh = device_mesh.ndim > 1 ? device_mesh["fsdp"] : device_mesh;
                //    model = apply_fully_sharded_data_parallelism(model, fsdp_mesh);
                //}
                //else if(distributed_config.pp_size > 1)
                //{
                //    var pp_mesh = device_mesh.ndim > 1 ? device_mesh["pp"] : device_mesh;
                //    model = apply_pipeline_parallelism(model, pp_mesh);
                //}
            }

            return model;
        }
    }
}
