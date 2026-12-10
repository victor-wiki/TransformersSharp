using PyException.common;
using System.Text.RegularExpressions;
using TorchSharp;
using TransformersSharp.core_model_loading;
using TransformersSharp.Extension;
using TransformersSharp.modeling_utils;
using TransformersSharp.quantizers;

namespace TransformersSharp.integrations
{
    public class accerate
    {
        public static dynamic check_and_set_device_map(dynamic device_map)
        {
            return null;////to do
        }

        /// <summary>
        /// Return the device on which `param_name` should be according to the `device_map`. If `valid_torch_device` is `True`,
        /// then if the device is `"disk"`, `"cpu"` will be returned instead.
        /// </summary>
        /// <param name="device_map"></param>
        /// <param name="param_name"></param>
        /// <param name="valid_torch_device"></param>
        /// <returns></returns>
        public static string get_device(Dictionary<string, dynamic> device_map, string param_name, bool valid_torch_device = false)
        {
            var device = expand_device_map(device_map, [param_name])[param_name];

            if (valid_torch_device && device == "disk")
            {
                return "cpu";
            }

            return device;
        }

        /// <summary>
        /// Compute the final `device_map` to use if we passed a value in ['auto', 'balanced', 'balanced_low_0', 'sequential'].
        /// Otherwise, we check for any device inconsistencies in the device_map.
        /// </summary>
        /// <param name="model"></param>
        /// <param name="device_map"></param>
        /// <param name="max_memory"></param>
        /// <param name="hf_quantizer"></param>
        /// <returns></returns>
        public static Dictionary<string, dynamic> get_device_map(PreTrainedModel model, dynamic device_map, Dictionary<dynamic, dynamic> max_memory, HfQuantizer hf_quantizer)
        {
            if (device_map is string str)
            {
                var no_split_modules = model._no_split_modules;
                var no_placement_params = model.getattr<List<string>>("no_placement_params", null);

                dynamic inferred_max_memory = null;

                if (device_map != "sequential")
                {
                    inferred_max_memory = get_balanced_memory(model, max_memory: max_memory, no_split_module_classes: no_split_modules,
                                                hf_quantizer: hf_quantizer,
                                                low_zero: (device_map == "balanced_low_0"));
                }
                else
                {
                    inferred_max_memory = get_max_memory(max_memory);
                }

                if (hf_quantizer is not null)
                {
                    inferred_max_memory = hf_quantizer.adjust_max_memory(inferred_max_memory);
                }

                device_map = infer_auto_device_map(model,
                            max_memory: inferred_max_memory,
                            no_split_module_classes: no_split_modules,
                            hf_quantizer: hf_quantizer,
                            no_placement_params: no_placement_params);

                if (hf_quantizer is not null)
                {
                    hf_quantizer.validate_environment(new Dictionary<string, dynamic>() { { "device_map", device_map } });
                }
            }

            return device_map;
        }

        public static dynamic infer_auto_device_map(PreTrainedModel model,
                                                    Dictionary<dynamic, dynamic> max_memory = null,
                                                    HashSet<string> no_split_module_classes = null,
                                                    bool verbose = false,
                                                    bool clean_result = true,
                                                    bool offload_buffers = false,
                                                    List<List<string>> tied_parameters = null,
                                                    HfQuantizer hf_quantizer = null,
                                                    List<string> no_placement_params = null)
        {
            return null; ////to do
        }

        public static dynamic get_max_memory(Dictionary<dynamic, dynamic> max_memory = null)
        {
            return null;////to do
        }

        /// <summary>
        /// Compute a `max_memory` dictionary for [`infer_auto_device_map`] that will balance the use of each available GPU.
        /// </summary>
        /// <param name="model"></param>
        /// <param name="max_memory"></param>
        /// <param name="no_split_module_classes"></param>
        /// <param name="hf_quantizer"></param>
        /// <param name="low_zero"></param>
        /// <returns></returns>
        public static dynamic get_balanced_memory(PreTrainedModel model, Dictionary<dynamic, dynamic> max_memory = null,
                                       HashSet<string> no_split_module_classes = null, HfQuantizer hf_quantizer = null, bool low_zero = false)
        {
            //// Get default / clean up max_memory
            //var user_not_set_max_memory = max_memory is null;
            //max_memory = get_max_memory(max_memory);

            //// Check the number of accelerators available
            //var accelerator_max_memory =ObjectHelper.CloneObject<Dictionary<dynamic,dynamic>> (max_memory);
            //accelerator_max_memory.Remove("cpu");
            //accelerator_max_memory.Remove("disk");

            //var num_devices = accelerator_max_memory.Where(item => item.Value > 0).Count();

            //if(num_devices == 0)
            //{
            //    return max_memory;
            //}

            //if(num_devices == 1)
            //{
            //    // We cannot do low_zero on just one GPU, but we will still reserve some memory for the buffer
            //    low_zero = false;

            //    // If user just asked us to handle memory usage, we should avoid OOM
            //    if(user_not_set_max_memory)
            //    {
            //        foreach(var key in max_memory.Keys)
            //        {
            //            if(key is int)
            //            {
            //                max_memory[key] *= 0.9; // 90% is a good compromise

            //                LogHelper.LogInfo($"We will use 90% of the memory on device {key} for storing the model, and 10% for the buffer to avoid OOM. " +
            //                    "You can set `max_memory` in to a higher value to use more memory (at your own risk).");

            //                break;
            //            }
            //        }
            //    }
            //}

            //module_sizes, leave_modules_sizes = compute_module_sizes(model, hf_quantizer);

            return null; ////to do
        }

        /// <summary>
        /// Prepare the `disk_offload_index` that will be used for reading offloaded parameters. If reading from a safetensors
        /// file, parameters which do not need any special WeightConverter operation during loading (i.e. they are used as-is, or only
        /// renamed) will be mapped to where they already reside on disk. Otherwise, the parameters will be resaved inside
        /// `disk_offload_folder` during loading.
        /// </summary>
        /// <param name="model"></param>
        /// <param name="disk_offload_folder"></param>
        /// <param name="checkpoint_files"></param>
        /// <param name="device_map"></param>
        /// <param name="sharded_metadata"></param>
        /// <param name="weight_mapping"></param>
        public static Dictionary<string, dynamic> accelerate_disk_offload(PreTrainedModel model, string disk_offload_folder, List<string> checkpoint_files,
                      Dictionary<string, dynamic> device_map, Dictionary<string, dynamic> sharded_metadata, List<WeightTransform> weight_mapping = null)
        {
            return null; ////to do
        }

        /// <summary>
        /// Expand a device map to return the correspondence parameter name to device.
        /// </summary>
        /// <param name="device_map"></param>
        /// <param name="param_names"></param>
        /// <returns></returns>
        public static Dictionary<string, dynamic> expand_device_map(Dictionary<string, dynamic> device_map, List<string> param_names)
        {
            if (device_map is null)
            {
                if (param_names != null)
                {
                    return param_names.ToDictionary(item => item, item => "cpu" as dynamic);
                }
            }

            // Here, we first sort by number of submodules, then length of the full string, to make sure to match correctly
            var device_map_regex = string.Join("|", device_map.Keys.OrderByDescending(key => (key.Count('.'), key.Length)).Select(k => $@"({k})"));

            var new_device_map = new Dictionary<string, dynamic>();

            if (param_names != null)
            {
                foreach (var param in param_names)
                {
                    var device_match = Regex.Match(param, device_map_regex);

                    new_device_map[param] = device_match.Success ? device_map[device_match.Value] : device_map.GetValueOrDefault("", "cpu");
                }
            }

            return new_device_map;
        }

        /// <summary>
        /// Write `weight` to disk inside `offload_folder`, and update `offload_index` accordingly. Everything is
        /// saved in `safetensors` format.
        /// </summary>
        /// <param name="weight"></param>
        /// <param name="weight_name"></param>
        /// <param name="offload_folder"></param>
        /// <param name="offload_index"></param>
        /// <returns></returns>
        public static Dictionary<string, dynamic> offload_weight(torch.Tensor weight, string weight_name, string offload_folder, Dictionary<string, dynamic> offload_index)
        {
            if (offload_folder is null)
            {
                throw new ValueError("The current `device_map` had weights offloaded to the disk, which needed to be re-saved. This is either " +
                                    "because the weights are not in `safetensors` format, or because the model uses an internal weight format " +
                                    "different than the one saved (i.e. most MoE models). Please provide an `offload_folder` for them in " +
                                    "`from_pretrained`.");
            }

            // Write the weight to disk
            var safetensor_file = Path.Combine(offload_folder, $"{weight_name}.safetensors");
            torch.save(weight, safetensor_file);

            // Update the offloading index
            var str_dtype = weight.dtype.ToString().Replace("torch.", "");
            offload_index[weight_name] = new Dictionary<string, dynamic>() { { "safetensors_file", safetensor_file }, { "weight_name", weight_name }, { "dtype", str_dtype } };

            return offload_index;
        }
    }
}
