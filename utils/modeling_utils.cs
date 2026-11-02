using HuggingFaceHubSharp;
using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;
using System.Runtime.InteropServices;
using TorchSharp;
using TransformersSharp.configuration_utils;
using TransformersSharp.conversion;
using TransformersSharp.Extension;
using TransformersSharp.modeling_utils;
using TransformersSharp.quantizers;

namespace TransformersSharp.utils
{
    public class modeling_utils
    {
        public static bool is_ds_init_called = false;

        // Global AttentionInterface shared by all models which do not need to overwrite any of the existing ones
        public static AttentionInterface ALL_ATTENTION_FUNCTIONS = new AttentionInterface();

        /// <summary>
        /// Get all the checkpoint filenames based on `pretrained_model_name_or_path`, and optional metadata if the
        /// checkpoints are sharded.
        /// </summary>
        /// <param name="pretrained_model_name_or_path"></param>
        /// <param name="variant"></param>
        /// <param name="gguf_file"></param>
        /// <param name="use_safetensors"></param>
        /// <param name="user_agent"></param>
        /// <param name="is_remote_code"></param>
        /// <param name="transformers_explicit_filename"></param>
        /// <param name="download_kwargs"></param>       
        /// <returns></returns>
        public static async Task<(List<string>, Dictionary<string, dynamic>)> get_resolved_checkpoint_files(string pretrained_model_name_or_path,
                                                            string variant,
                                                            string gguf_file,
                                                            bool? use_safetensors,
                                                            Dictionary<string, dynamic> user_agent,
                                                            bool is_remote_code,  // Because we can't determine this inside this function, we need it to be passed in
                                                            PreTrainedConfig config = null,
                                                            Dictionary<string, dynamic> download_kwargs = null)
        {
            download_kwargs ??= new Dictionary<string, dynamic>();
            var cache_dir = download_kwargs.get<string>("cache_dir");
            var force_download = download_kwargs.get("force_download", false);
            var proxies = download_kwargs.get<Dictionary<string, string>>("proxies");
            var local_files_only = download_kwargs.get<bool>("local_files_only", false);
            var token = download_kwargs.get<dynamic>("token");
            var revision = download_kwargs.get<string>("revision") ?? "main";
            var subfolder = download_kwargs.get<string>("subfolder") ?? "";
            var commit_hash = download_kwargs.get<string>("commit_hash");
            var transformers_explicit_filename = config?.getattr<string>("transformers_weights", null);

            if (transformers_explicit_filename is not null)
            {
                if (!transformers_explicit_filename.EndsWith(".safetensors") && !transformers_explicit_filename.EndsWith(".safetensors.index.json"))
                {
                    if (transformers_explicit_filename != "adapter_model.bin")
                    {
                        throw new ValueError("The transformers file in the config seems to be incorrect: it is neither a safetensors file " +
                            "(*.safetensors) nor a safetensors index file (*.safetensors.index.json): " +
                            $"{transformers_explicit_filename}");
                    }
                }
            }

            var is_sharded = false;
            string resolved_archive_file = null;

            if (pretrained_model_name_or_path is not null && gguf_file is null)
            {
                var is_local = Directory.Exists(pretrained_model_name_or_path);

                string archive_file = null;
                string filename = null;

                // If the file is a local folder (but not in the HF_HOME cache, even if it's technically local)
                if (is_local)
                {
                    if (transformers_explicit_filename is not null)
                    {
                        var base_dir = Path.Combine(pretrained_model_name_or_path, subfolder);
                        archive_file = Path.Combine(base_dir, transformers_explicit_filename);

                        bool contained = false;

                        // Just a small check to make sure `transformers_explicit_filename` does not escape the base_dir, i.e. it does not
                        // contain `..` for example
                        try
                        {
                            var absolute_base_dir = Path.GetFullPath(base_dir);
                            var absolute_archive_file = Path.GetFullPath(archive_file);
                            contained = PathHelper.GetCommonPath([absolute_base_dir, absolute_archive_file]) == absolute_base_dir;
                        }
                        catch (Exception ex)
                        {

                        }

                        if (!contained)
                        {
                            throw new ValueError($"`transformers_weights` must reference a file inside the model directory, got {transformers_explicit_filename}");
                        }

                        is_sharded = transformers_explicit_filename.EndsWith(".safetensors.index.json");
                    }
                    else if (use_safetensors != false && File.Exists(Path.Combine(pretrained_model_name_or_path, subfolder, _add_variant(UtilsInitor.SAFE_WEIGHTS_NAME, variant))))
                    {
                        // Load from a safetensors checkpoint
                        archive_file = Path.Combine(pretrained_model_name_or_path, subfolder, _add_variant(UtilsInitor.SAFE_WEIGHTS_NAME, variant));
                    }
                    else if (use_safetensors != false && File.Exists(Path.Combine(pretrained_model_name_or_path, subfolder, _add_variant(UtilsInitor.SAFE_WEIGHTS_INDEX_NAME, variant))))
                    {
                        // Load from a sharded safetensors checkpoint
                        archive_file = Path.Combine(pretrained_model_name_or_path, subfolder, _add_variant(UtilsInitor.SAFE_WEIGHTS_INDEX_NAME, variant));
                    }
                    else if (use_safetensors != false && File.Exists(Path.Combine(pretrained_model_name_or_path, subfolder, _add_variant(UtilsInitor.WEIGHTS_NAME, variant))))
                    {
                        // Load from a PyTorch checkpoint
                        archive_file = Path.Combine(pretrained_model_name_or_path, subfolder, _add_variant(UtilsInitor.WEIGHTS_NAME, variant));
                    }
                    else if (use_safetensors != true && File.Exists(Path.Combine(pretrained_model_name_or_path, subfolder, _add_variant(UtilsInitor.WEIGHTS_INDEX_NAME, variant))))
                    {
                        // Load from a sharded PyTorch checkpoint
                        archive_file = Path.Combine(pretrained_model_name_or_path, subfolder, _add_variant(UtilsInitor.WEIGHTS_INDEX_NAME, variant));
                    }
                    else if (use_safetensors == true)
                    {
                        throw new OSError($"Error no file named {_add_variant(UtilsInitor.SAFE_WEIGHTS_NAME, variant)} found in directory" +
                            $" {pretrained_model_name_or_path}.");
                    }
                    else
                    {
                        throw new OSError($"Error no file named {_add_variant(UtilsInitor.SAFE_WEIGHTS_NAME, variant)}, or {_add_variant(UtilsInitor.WEIGHTS_NAME, variant)}," +
                            $" found in directory {pretrained_model_name_or_path}.");
                    }
                }
                else if (File.Exists(Path.Combine(subfolder, pretrained_model_name_or_path)))
                {
                    archive_file = pretrained_model_name_or_path;

                    is_local = true;
                }
                else
                {
                    // set correct filename                    
                    is_sharded = false;

                    if (transformers_explicit_filename is not null)
                    {
                        filename = transformers_explicit_filename;
                        is_sharded = transformers_explicit_filename.EndsWith(".safetensors.index.json");
                    }
                    else if (use_safetensors != false)
                    {
                        filename = _add_variant(UtilsInitor.SAFE_WEIGHTS_NAME, variant);
                    }
                    else
                    {
                        filename = _add_variant(UtilsInitor.WEIGHTS_NAME, variant);
                    }

                    // Prepare set of kwargs for hub functions
                    var has_file_kwargs = new Dictionary<string, dynamic>()
                    {
                        {"revision", revision},
                        {"proxies", proxies},
                        {"token", token},
                        {"cache_dir", cache_dir},
                        {"local_files_only", local_files_only}
                    };

                    var cached_file_kwargs = new Dictionary<string, dynamic>()
                    {
                        {"force_download", force_download},
                        {"user_agent", user_agent},
                        {"subfolder", subfolder},
                        {"_raise_exceptions_for_gated_repo", false},
                        {"_raise_exceptions_for_missing_entries", false},
                        {"_commit_hash", commit_hash}
                     };

                    cached_file_kwargs.update(has_file_kwargs);

                    var can_auto_convert = !constants.is_offline_mode() //for obvious reasons
                                                                        // If we are in a CI environment or in a pytest run, we prevent the conversion
                        && !import_utils.is_env_variable_true("DISABLE_SAFETENSORS_CONVERSION")
                        && !is_remote_code // converter bot does not work on remote code
                        && subfolder == ""; // converter bot does not work on subfolders                   

                    try
                    {
                        // Load from URL or cache if already cached
                        // Since we set _raise_exceptions_for_missing_entries=False, we don't get an exception but a None
                        // result when internet is up, the repo and revision exist, but the file does not.
                        resolved_archive_file = await hub.cached_file(pretrained_model_name_or_path, filename, kwargs: cached_file_kwargs.clone());

                        // Try safetensors files first if not already found
                        if (resolved_archive_file is null && filename == _add_variant(UtilsInitor.SAFE_WEIGHTS_NAME, variant))
                        {
                            // Maybe the checkpoint is sharded, we try to grab the index name in this case.
                            resolved_archive_file = await hub.cached_file(pretrained_model_name_or_path, _add_variant(UtilsInitor.SAFE_WEIGHTS_INDEX_NAME, variant), cached_file_kwargs.clone());

                            if (resolved_archive_file is not null)
                            {
                                is_sharded = true;
                            }
                            else if (use_safetensors == true)
                            {
                                if (revision == "main" && can_auto_convert)
                                {
                                    var result = await safetensors_conversion.auto_conversion(pretrained_model_name_or_path, cached_file_kwargs: cached_file_kwargs.clone());

                                    resolved_archive_file = result.Item1;
                                    revision = result.Item2;
                                    is_sharded = result.Item3;
                                }

                                cached_file_kwargs["revision"] = revision;

                                if (resolved_archive_file is null)
                                {
                                    throw new OSError($"{pretrained_model_name_or_path} does not appear to have a file named" +
                                        $" {_add_variant(UtilsInitor.SAFE_WEIGHTS_NAME, variant)} or {_add_variant(UtilsInitor.SAFE_WEIGHTS_INDEX_NAME, variant)} " +
                                        "and thus cannot be loaded with `safetensors`. Please do not set `use_safetensors=True`.");
                                }
                            }
                            else
                            {
                                // This repo has no safetensors file of any kind, we switch to PyTorch.
                                filename = _add_variant(UtilsInitor.WEIGHTS_NAME, variant);

                                resolved_archive_file = await hub.cached_file(pretrained_model_name_or_path, filename, kwargs: cached_file_kwargs.clone());
                            }
                        }

                        // Then try `.bin` files
                        if (resolved_archive_file is null && filename == _add_variant(UtilsInitor.WEIGHTS_NAME, variant))
                        {
                            // Maybe the checkpoint is sharded, we try to grab the index name in this case.
                            resolved_archive_file = await hub.cached_file(pretrained_model_name_or_path, _add_variant(UtilsInitor.WEIGHTS_INDEX_NAME, variant), kwargs: cached_file_kwargs.clone());

                            if (resolved_archive_file is not null)
                            {
                                is_sharded = true;
                            }
                        }

                        // If we have a match, but it's `.bin` format, try to launch safetensors conversion for next time
                        if (resolved_archive_file is not null)
                        {
                            var safe_weights_name = is_sharded ? UtilsInitor.SAFE_WEIGHTS_INDEX_NAME : UtilsInitor.SAFE_WEIGHTS_NAME;

                            if (ArrayHelper.GetArray(UtilsInitor.WEIGHTS_NAME, UtilsInitor.WEIGHTS_INDEX_NAME).Contains(filename)
                                && !hub.has_file(pretrained_model_name_or_path, safe_weights_name, kwargs: has_file_kwargs)
                                && can_auto_convert)
                            {
                                //do not use await here, otherwise the following code will be holing up
                                Task.Run(() =>
                                {
                                    safetensors_conversion.auto_conversion(pretrained_model_name_or_path, ignore_errors_during_conversion: true, cached_file_kwargs: cached_file_kwargs);
                                });
                            }
                        }
                        // If no match, raise appropriare errors
                        else
                        {
                            string localModelDatFilePath = config?.LocalModelDatFilePath;

                            if(localModelDatFilePath == null || !File.Exists(localModelDatFilePath))
                            {
                                // Otherwise, no PyTorch file was found
                                if (variant is not null && hub.has_file(pretrained_model_name_or_path, UtilsInitor.WEIGHTS_NAME, kwargs: has_file_kwargs))
                                {
                                    throw new OSError($"{pretrained_model_name_or_path} does not appear to have a file named" +
                                        $" {_add_variant(UtilsInitor.WEIGHTS_NAME, variant)} but there is a file without the variant" +
                                        $" {variant}. Use `variant=None` to load this model from those weights.");
                                }
                                else
                                {
                                    throw new OSError($"{pretrained_model_name_or_path} does not appear to have a file named" +
                                        $" {_add_variant(UtilsInitor.WEIGHTS_NAME, variant)} or {_add_variant(UtilsInitor.SAFE_WEIGHTS_NAME, variant)}.");
                                }
                            }      
                            else
                            {
                                resolved_archive_file = localModelDatFilePath;
                            }
                        }
                    }
                    catch (Exception)
                    {
                        throw new OSError($"Can't load the model for '{pretrained_model_name_or_path}'. If you were trying to load it" +
                            " from 'https://huggingface.co/models', make sure you don't have a local directory with the" +
                            $" same name. Otherwise, make sure '{pretrained_model_name_or_path}' is the correct path to a" +
                            $" directory containing a file named {_add_variant(UtilsInitor.WEIGHTS_NAME, variant)}.");
                    }
                }

                if (is_local)
                {
                    LogHelper.LogInfo($"loading weights file {archive_file}");
                    resolved_archive_file = archive_file;
                }
                else
                {
                    LogHelper.LogInfo($"loading weights file {filename} from cache at {resolved_archive_file}");
                }
            }
            else if (gguf_file is not null)
            {
                ////to do
            }

            // We now download and resolve all checkpoint files if the checkpoint is sharded
            List<string> checkpoint_files = null;
            Dictionary<string, dynamic> sharded_metadata = null;

            if (is_sharded)
            {
                var result = await hub.get_checkpoint_shard_files(
                     pretrained_model_name_or_path,
                     resolved_archive_file,
                     cache_dir: cache_dir,
                     force_download: force_download,
                     proxies: proxies,
                     local_files_only: local_files_only,
                     token: token,
                     user_agent: user_agent,
                     revision: revision,
                     subfolder: subfolder,
                     _commit_hash: commit_hash
                  );

                checkpoint_files = result.Item1;
                sharded_metadata = result.Item2;
            }
            else
            {
                checkpoint_files = pretrained_model_name_or_path is not null && resolved_archive_file is not null ? [resolved_archive_file] : null;
            }

            return (checkpoint_files, sharded_metadata);
        }

        public static string _add_variant(string weights_name, string variant = null)
        {
            if (variant is not null)
            {
                var fn = Path.GetFileName(weights_name);

                var path = Path.GetFileNameWithoutExtension(fn);
                var name = Path.GetExtension(fn).Substring(1);

                weights_name = $"{path}.{variant}.{name}";
            }

            return weights_name;
        }

        /// <summary>
        /// Reads a `safetensor` or a `.bin` checkpoint file. We load the checkpoint on "cpu" by default.
        /// 
        /// When `disable_mmap` is True, safetensors files are read fully into memory instead of
        /// being memory-mapped. When `disable_mmap` is None (default), it is auto-detected to True
        /// on hf-mount FUSE filesystems (see `_is_on_hf_mount`).
        /// </summary>
        /// <param name="checkpoint_file"></param>
        /// <param name="map_location"></param>
        /// <param name="weights_only"></param>
        /// <param name="disable_mmap"></param>
        /// <returns></returns>
        public static Dictionary<string, torch.Tensor> load_state_dict(PreTrainedModel model, string checkpoint_file, string map_location = "cpu", bool weights_only = true, bool? disable_mmap = null, PreTrainedConfig config = null)
        {
            var checkpoint_path = checkpoint_file;

            if (disable_mmap is null)
            {
                disable_mmap = is_on_hf_mount(checkpoint_path);
            }

            // Use safetensors if possible
            if (checkpoint_path?.EndsWith(".safetensors") == true) ////to do
            {
                if (disable_mmap == true && map_location != "meta")
                {
                    byte[] bytes = File.ReadAllBytes(checkpoint_path);

                    //var file = SafeTensorSerializer.ReadFile("weights.safetensors");
                    ////var weights = file.GetTensor("weights");
                    ////var data = weights.GetBytes();

                    //var safeTensorFile = SafeTensorSerializer.Deserialize(bytes);

                    //var state_dict = new Dictionary<string, torch.Tensor>();

                    //if (map_location != "cpu")
                    //{
                    //    state_dict = state_dict.ToDictionary(item => item.Key, item => item.Value.to(map_location));
                    //}

                    //return state_dict;
                }

                ////to do
            }

            // Fallback to torch.load (if weights_only was explicitly False, do not check safety as this is known to be unsafe)
            if (weights_only)
            {
                ////to do
            }

            var extra_args = new Dictionary<string, dynamic>();

            // mmap can only be used with files serialized with zipfile-based format.
            if (map_location != "meta" && checkpoint_path is not null && FileHelper.IsZipFile(checkpoint_path))
            {
                extra_args.Add("mmap", true);
            }

            var state_dict = model.state_dict();
            var defaultDevice = torch.get_default_device();

            if (state_dict != null && state_dict.FirstOrDefault().Value.device.type != defaultDevice.type)
            {
                model.reset_parameters();
                model.reset_buffers();
            }

            string localModelDatFilePath = config?.LocalModelDatFilePath;
            string filePath = null;

            if (localModelDatFilePath != null && File.Exists(localModelDatFilePath))
            {
                filePath = localModelDatFilePath;
            }
            else
            {
                filePath = checkpoint_file;
            }

            if(Path.GetExtension(filePath).ToLower() != ".dat")
            {
                throw new FormatException("The model file is not dat format!");
            }

            var result = model.load(filePath, false, null, null);

            state_dict = model.state_dict();

            return state_dict;
        }

        public static Dictionary<string, torch.Tensor> safe_load_bytes(byte[] bytes)
        {
            //flat = deserialize(data)
            //return _view2torch(flat)
            return new Dictionary<string, torch.Tensor>(); ////to do
        }

        public static bool is_on_hf_mount(string path)
        {
            if (!RuntimeInformation.IsOSPlatform(OSPlatform.Linux))
            {
                return false;
            }

            try
            {
                var real = PathHelper.GetFileRealPath(path);

                var lines = File.ReadAllLines("/proc/mounts");

                var entries = lines.Select(item => item.Split(' '))
                              .Where(item => item.Length >= 2)
                              .Select(item => (item[0], item[1]))
                              .OrderByDescending(item => item.Item2)
                              .ToArray();


                foreach (var item in entries)
                {
                    var dev = item.Item1;
                    var mp = item.Item2;

                    if (real == mp && real.StartsWith(mp.TrimEnd('/') + "/"))
                    {
                        return dev == "hf-mount";
                    }
                }

            }
            catch (Exception ex)
            {
            }

            return false;
        }

        /// <summary>
        /// Returns the first found floating dtype in `state_dict` if there is one, otherwise returns the first dtype.
        /// </summary>
        /// <param name="state_dict"></param>
        /// <returns></returns>
        public static torch.ScalarType get_state_dict_dtype(Dictionary<string, torch.Tensor> state_dict)
        {
            foreach (var t in state_dict.Values)
            {
                // We cannot instantiate a whole model under float4/8_xxx dtypes (torch does not allow setting them as default dtype)
                if (t.is_floating_point() && "float8_" != t.dtype.ToString() && "float4_" != t.dtype.ToString())
                {
                    return t.dtype;
                }
            }

            // if no floating dtype was found return whatever the first dtype is
            if (state_dict.Count == 0)
            {
                return torch.float32;
            }

            return state_dict.Values.FirstOrDefault().dtype;
        }

        /// <summary>
        /// Locally change the torch default dtype to `dtype`, and restore the old one upon exiting the context.
        /// If `model_class_name` is provided, it's used to provide a more helpful error message if `dtype` is not valid.
        /// </summary>
        /// <param name="dtype"></param>
        /// <param name="model_class_name"></param>
        public static void local_torch_dtype(torch.ScalarType dtype, string model_class_name = null)
        {
            // Just a more helping error before we set `torch.set_default_dtype` later on which would crash in this case
            ////to do
            var original_dtype = torch.get_default_dtype();

            try
            {
                torch.set_default_dtype(dtype);

                return;
            }
            catch (Exception)
            {
            }
            finally
            {
                torch.set_default_dtype(original_dtype);
            }
        }

        /// <summary>
        /// This function warm-ups the caching allocator based on the size of the model tensors that will reside on each
        /// device. It allows to have one large call to Malloc, instead of recursively calling it later when loading
        /// the model, which is actually the loading speed bottleneck.
        /// Calling this function allows to cut the model loading time by a very large margin.
        /// </summary>
        /// <param name="model"></param>
        /// <param name="expanded_device_map"></param>
        /// <param name="hf_quantizer"></param>
        public static void caching_allocator_warmup(PreTrainedModel model, Dictionary<string, dynamic> expanded_device_map, HfQuantizer hf_quantizer)
        {
            ////to do
        }

        /// <summary>
        /// Test if a device context manager is currently in use, or if it is not the case, check if the default device
        /// is not "cpu". This is used to infer the correct device to load the model on, in case `device_map` is not provided.
        /// </summary>
        /// <returns></returns>
        public static torch.Device? get_torch_context_manager_or_global_device()
        {
            var device_in_context = torch.rand([]).device;
            var default_device = torch.get_default_device();

            // This case means no context manager was used -> we still check if the default that was potentially set is not cpu
            if (device_in_context == default_device)
            {
                if (default_device != torch.device("cpu"))
                {
                    return default_device;
                }

                return null;
            }

            return device_in_context;
        }
    }
}
