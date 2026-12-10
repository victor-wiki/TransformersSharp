using HuggingFaceHubSharp;
using SharpUtility.Extension;
using SharpUtility.Helper;

namespace TransformersSharp.utils
{
    public class dynamic_module_utils
    {
        public const int TIME_OUT_REMOTE_CODE = 15;

        /// <summary>
        /// Resolves the `trust_remote_code` argument. If there is remote code to be loaded, the user must opt-in to loading it.
        /// </summary>
        /// <param name="trust_remote_code"></param>
        /// <param name="model_name"></param>
        /// <param name="has_local_code"></param>
        /// <param name="has_remote_code"></param>
        /// <param name="error_message"></param>
        /// <param name="upstream_repo"></param>
        /// <returns>The resolved `trust_remote_code` value.</returns>
        public static bool resolve_trust_remote_code(bool? trust_remote_code, string model_name, bool has_local_code, bool has_remote_code,
                                                        string error_message = null, string upstream_repo = null)
        {
            if (error_message is null)
            {
                if (upstream_repo is not null)
                {
                    error_message = $"The repository {model_name} references custom code contained in {upstream_repo} which " +
                                    $"must be executed to correctly load the model. You can inspect the repository " +
                                    $"content at https://hf.co/{upstream_repo} .\n";
                }
                else if (Directory.Exists(model_name))
                {
                    error_message = $"The repository {model_name} contains custom code which must be executed " +
                                    $"to correctly load the model. You can inspect the repository " +
                                    $"content at {Path.GetFullPath(model_name)} .\n";
                }
                else
                {
                    error_message = $"The repository {model_name} contains custom code which must be executed " +
                                    $"to correctly load the model. You can inspect the repository " +
                                    $"content at https://hf.co/{model_name} .\n";
                }
            }

            if (trust_remote_code is null)
            {
                if (has_local_code)
                {
                    trust_remote_code = false;
                }
                else if (has_remote_code && TIME_OUT_REMOTE_CODE > 0)
                {
                    try
                    {
                        while (trust_remote_code == true)
                        {
                            Console.WriteLine($"{error_message} You can inspect the repository content at https://hf.co/{model_name}.\n" +
                                              $"You can avoid this prompt in future by passing the argument `trust_remote_code=True`.\n\n" +
                                              $"Do you wish to run the custom code? [y/N] ");

                            string answer = Console.ReadLine().Trim().ToLower();

                            if (answer == "yes" || answer == "y" || answer == "1")
                            {
                                trust_remote_code = true;
                            }
                            else
                            {
                                trust_remote_code = false;
                            }
                        }
                    }
                    catch (Exception ex)
                    {
                        throw new Exception($"{error_message} You can inspect the repository content at https://hf.co/{model_name}.\n" +
                            "Please pass the argument `trust_remote_code=True` to allow custom code to be run.");
                    }
                }
            }

            if (has_remote_code && !has_local_code && trust_remote_code != true)
            {
                throw new Exception($"{error_message} You can inspect the repository content at https://hf.co/{model_name}.\n" +
                                    "Please pass the argument `trust_remote_code=True` to allow custom code to be run.");
            }

            return trust_remote_code ?? false;
        }

        /// <summary>
        /// Extracts a class from a module file, present in the local folder or repository of a model.
        /// </summary>
        /// <param name="class_reference"></param>
        /// <param name="pretrained_model_name_or_path"></param>
        /// <param name="cache_dir"></param>
        /// <param name="force_download"></param>
        /// <param name="proxies"></param>
        /// <param name="token"></param>
        /// <param name="revision"></param>
        /// <param name="local_files_only"></param>
        /// <param name="repo_type"></param>
        /// <param name="code_revision"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public static async Task<Type> get_class_from_dynamic_module(string class_reference,
                                                        string pretrained_model_name_or_path,
                                                        string cache_dir = null,
                                                        bool force_download = false,
                                                        Dictionary<string, string> proxies = null,
                                                        dynamic token = null,
                                                        string revision = null,
                                                        bool local_files_only = false,
                                                        string repo_type = null,
                                                        string code_revision = null,
                                                        Dictionary<string, dynamic> kwargs = null)
        {
            string repo_id = null;

            // Catch the name of the repo if it's specified in `class_reference`
            if (class_reference.Contains("--"))
            {
                var items = class_reference.Split("--");
                repo_id = items[0];

                class_reference = items[1];
            }
            else
            {
                repo_id = pretrained_model_name_or_path;
            }

            var items2 = class_reference.Split(".");

            var module_file = items2[0];
            var class_name = items2[1];

            if (code_revision is null && pretrained_model_name_or_path == repo_id)
            {
                code_revision = revision;
            }

            // And lastly we get the class inside our newly created module
            var final_module = await get_cached_module_file(repo_id,
                                                           module_file + ".py",
                                                           cache_dir: cache_dir,
                                                           force_download: force_download,
                                                           proxies: proxies,
                                                           token: token,
                                                           revision: code_revision,
                                                           local_files_only: local_files_only,
                                                           repo_type: repo_type);

            //return get_class_in_module(class_name, final_module, force_reload: force_download); ////to do
            return null;
        }

        /// <summary>
        /// Prepares Downloads a module from a local folder or a distant repo and returns its path inside the cached Transformers module.
        /// </summary>
        /// <param name="pretrained_model_name_or_path"></param>
        /// <param name="module_file"></param>
        /// <param name="cache_dir"></param>
        /// <param name="force_download"></param>
        /// <param name="proxies"></param>
        /// <param name="token"></param>
        /// <param name="revision"></param>
        /// <param name="local_files_only"></param>
        /// <param name="repo_type"></param>
        /// <param name="_commit_hash"></param>
        /// <param name="deprecated_kwargs"></param>
        /// <returns></returns>
        public static async Task<string> get_cached_module_file(string pretrained_model_name_or_path,
                                                    string module_file,
                                                    string cache_dir = null,
                                                    bool force_download = false,
                                                    Dictionary<string, string> proxies = null,
                                                    dynamic token = null,
                                                    string revision = null,
                                                    bool local_files_only = false,
                                                    string repo_type = null,
                                                    string _commit_hash = null,
                                                    Dictionary<string, dynamic> deprecated_kwargs = null)
        {
            if (constants.is_offline_mode() && !local_files_only)
            {
                LogHelper.LogInfo("Offline mode: forcing local_files_only=True");
                local_files_only = true;
            }

            // Download and cache module_file from the repo `pretrained_model_name_or_path` of grab it if it's a local file.
            bool is_local = Directory.Exists(pretrained_model_name_or_path);
            string cached_module = null;
            string submodule = null;

            if (!is_local)
            {
                submodule = Path.Combine(pretrained_model_name_or_path.Split('/'));////to do

                cached_module = file_download.try_to_load_from_cache(pretrained_model_name_or_path, module_file, cache_dir: cache_dir, revision = _commit_hash, repo_type: repo_type);
            }

            var new_files = new List<string>();

            string resolved_module_file = null;

            try
            {
                var args = new Dictionary<string, dynamic>()
                {
                    {"cache_dir" , cache_dir },
                    {"force_download" , force_download },
                    {"proxies" , proxies },
                    {"local_files_only" , local_files_only },
                    {"token" , token },
                    {"revision" , revision },
                    {"repo_type" , repo_type },
                    {"_commit_hash" , _commit_hash }
                };

                // Load from URL or cache if already cached
                resolved_module_file = await hub.cached_file(pretrained_model_name_or_path, module_file, args.clone());

                if (!is_local && cached_module != resolved_module_file)
                {
                    new_files.Add(module_file);
                }
            }
            catch (Exception ex)
            {
                LogHelper.LogInfo($"Could not locate the {module_file} inside {pretrained_model_name_or_path}.");
                throw ex;
            }

            // Check we have all the requirements in our environment
            //modules_needed = check_imports(resolved_module_file); ////to do

            if (is_local)
            {
                string local_model_name = null;//// to do _sanitize_module_name(os.path.basename(os.path.normpath(pretrained_model_name_or_path)));
                string local_source_files_hash = null;//// _compute_local_source_files_hash(pretrained_model_name_or_path, resolved_module_file)

                if (local_model_name is not null)
                {
                    submodule = local_source_files_hash = Path.Combine([local_model_name, local_source_files_hash]);
                }
                else
                {
                    submodule = local_source_files_hash;
                }
            }

            // Now we move the module inside our cached dynamic modules.
            var full_submodule = hub.TRANSFORMERS_DYNAMIC_MODULE_NAME + Path.DirectorySeparatorChar + submodule;
            ////create_dynamic_module(full_submodule); //to do
            var submodule_path = Path.Combine(hub.HF_MODULES_CACHE, full_submodule);

            if (is_local)
            {
                // We copy local files to avoid putting too many folders in sys.path. This copy is done when the file is new or
                // has changed since last copy.
                if (!File.Exists(Path.Combine(submodule_path, module_file)) || !FileHelper.IsEqual(resolved_module_file, Path.Combine(submodule_path, module_file)))
                {
                    FileHelper.MakeDir(Path.GetDirectoryName(Path.Combine(submodule_path, module_file)));

                    File.Copy(resolved_module_file, Path.Combine(submodule_path, module_file));
                }

                ////to do
            }
            else
            {
                // Get the commit hash
                var commit_hash = hub.extract_commit_hash(resolved_module_file, _commit_hash);

                // The module file will end up being placed in a subfolder with the git hash of the repo. This way we get the
                // benefit of versioning.
                submodule_path = Path.Combine(submodule_path, commit_hash);
                full_submodule = full_submodule + Path.DirectorySeparatorChar + commit_hash;
                var full_submodule_module_file_path = Path.Combine(full_submodule, module_file);

                //create_dynamic_module(Path(full_submodule_module_file_path).parent);////to do

                if (!File.Exists(Path.Combine(submodule_path, module_file)))
                {
                    File.Copy(resolved_module_file, Path.Combine(submodule_path, module_file));
                }

                // Make sure we also have every file with relative
                ////to do
            }

            if (new_files.Count > 0 && revision is null)
            {
                ////to do
            }

            return Path.Combine(full_submodule, module_file);
        }
    }
}
