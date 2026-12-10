using PyException.common;
using TorchSharp;
using TransformersSharp.utils;
using static TorchSharp.torch;

namespace TransformersSharp.distributed
{
    public class Utils
    {
        /// <summary>
        /// Initialize torch.distributed if not already initialized.
        /// If `device_type` is not given, it is detected from the current accelerator.
        /// </summary>
        /// <param name="device_type"></param>
        public static void ensure_torch_distributed(string device_type = null)
        {
            //if(!torch.distributed.is_initialized()) ////to do
            {
                if (device_type is null)
                {
                    //device_type = torch._C._get_accelerator().type;////to do
                }

                if (device_type == "mps")
                {
                    device_type = "cpu";
                }

                try
                {
                    var rank = Environment.GetEnvironmentVariable("RANK");
                    var local_rank = Environment.GetEnvironmentVariable("LOCAL_RANK");
                    var world_size = Environment.GetEnvironmentVariable("WORLD_SIZE");

                    var backend_map = new Dictionary<string, string>()
                    {
                        {"cuda", "nccl"},
                        {"cpu", "gloo"},
                        {"xpu", "xccl"},
                        {"hpu", "hccl"},
                        {"neuron", "neuron"},
                        {"tpu", "tpu_dist"}
                    };

                    var backend = backend_map.GetValueOrDefault(device_type);

                    // Bind the accelerator before init so the process group is created with a
                    // device_id, otherwise collectives like barrier() warn (and may spin up an
                    // extra NCCL comm) about the missing device binding.
                    Device device_id = null;

                    if (device_type != "cpu")
                    {
                        //torch.getattr(device_type).set_device(local_rank); ////to do
                        device_id = torch.device(device_type, int.Parse(local_rank));
                    }

                    //torch.distributed.init_process_group( ////to do
                    //    backend: backend,
                    //    rank: rank,
                    //    world_size: world_size,
                    //    device_id: device_id,
                    //    // Sharded loading takes tens of minutes with high rank skew; the default 10-minute watchdog is too short
                    //    timeout: TimeSpan.FromHours(2)
                    //    );
                }
                catch (Exception ex)
                {

                    throw new OSError("We tried to initialize torch.distributed for you, but it failed. Make " +
                        "sure you init torch distributed in your script to use distributed training.");
                }
            }
        }

        public static bool is_torch_distributed_initialized()
        {
            if (!import_utils.is_torch_distributed_available())
            {
                return false;
            }

            return false; // torch.distributed.is_initialized(); ////to do
        }

        public static int get_torch_distributed_world_size()
        {
            if (!is_torch_distributed_initialized())
            {
                return 0;
            }

            return 0;// torch.distributed.get_rank(); ////to do
        }

        /// <summary>
        /// Sets up the device mesh and initialized the backend for tensor parallelism.
        /// This function is called when the model is loaded and the TP plan is set to 'auto'.
        /// </summary>
        /// <param name="tp_plan"></param>
        /// <param name="tp_size"></param>
        /// <param name="device_mesh"></param>
        /// <param name="device_map"></param>
        public static (Dictionary<string, dynamic>, dynamic) initialize_tensor_parallelism(dynamic tp_plan, int? tp_size = null, dynamic device_mesh = null, Dictionary<string, dynamic> device_map = null)
        {
            if (tp_size is not null && tp_plan is null)
            {
                throw new ValueError("tp_plan has to be set when tp_size is passed.");
            }

            if (tp_plan is not null && device_map is not null)
            {
                throw new ValueError("`tp_plan` and `device_map` are mutually exclusive. Choose either one for parallelization.");
            }

            if (device_mesh is null)
            {
                var device_type = torch.get_default_device().type;

                if (device_type == DeviceType.MPS)
                {
                    device_type = DeviceType.CPU;
                }

                if (device_type != DeviceType.CPU)
                {
                    ////to do
                }
                else
                {
                    var tp_device = torch.device(device_type);
                    ////to do
                }
            }
            else
            {
                if (device_mesh.ndim > 1)
                {
                    if (!device_mesh.mesh_dim_names.Contains("tp"))
                    {
                        throw new ValueError("When using `tp_plan` and n-d `device_mesh`, it must contain a 'tp' dimension. " +
                            "Please provide a valid `device_mesh`.");
                    }

                    device_mesh = device_mesh["tp"];
                }

                device_map = new Dictionary<string, dynamic>() { { device_mesh.device_type, int.Parse(Environment.GetEnvironmentVariable("LOCAL_RANK")) } };
            }

            return (device_map, device_mesh);
        }

        public static bool is_dtensor(object obj)
        {
            if (!import_utils.is_torch_distributed_available())
            {
                return false;
            }

            return false;
        }

        public static bool is_local_dist_rank_0()
        {
            return is_torch_distributed_initialized() && int.Parse(Environment.GetEnvironmentVariable("LOCAL_RANK") ?? "-1") == 0;
        }

        internal static int _get_torch_distributed_world_size()
        {
            if(!is_torch_distributed_initialized())
            {
                return 1;
            }

            return 1; // torch.distributed.get_world_size(); ////to do
        }

        public static bool is_available()
        {
            return false; ////to do
        }
    }
}
