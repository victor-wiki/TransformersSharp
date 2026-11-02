using HuggingFaceHubSharp;
using HuggingFaceHubSharp.errors;
using HuggingFaceHubSharp.Model;
using Newtonsoft.Json;
using PyException.common;
using PyException.httpx;
using SharpUtility.Extension;
using SharpUtility.Helper;
using System.Net.Http.Json;
using System.Text.RegularExpressions;

namespace TransformersSharp.utils
{
    public class hub
    {
        private static HfApi _hf_api;

        public const string LEGACY_PROCESSOR_CHAT_TEMPLATE_FILE = "chat_template.json";
        public const string CHAT_TEMPLATE_FILE = "chat_template.jinja";
        public const string CHAT_TEMPLATE_DIR = "additional_chat_templates";
        public const string HOST = "https://huggingface.co";
        public const string TRANSFORMERS_DYNAMIC_MODULE_NAME = "transformers_modules";
        public static string HF_MODULES_CACHE => Environment.GetEnvironmentVariable("HF_MODULES_CACHE") ?? Path.Combine(constants.HF_HOME, "modules");

        public static readonly string SESSION_ID = Guid.NewGuid().ToString("N");

        public static HfApi hf_api()
        {
            if (_hf_api == null)
            {
                _hf_api = new HfApi(library_name: "transformers", library_version: Initor.VERSION);
            }

            return _hf_api;
        }

        public static async Task<string> cached_file(string path_or_repo_id, string filename,
                                                            string cache_dir = null,
                                                            bool force_download = false,
                                                            Dictionary<string, string> proxies = null,
                                                            dynamic token = null,
                                                            dynamic revision = null,
                                                            bool local_files_only = false,
                                                            string subfolder = "",
                                                            string repo_type = null,
                                                            dynamic user_agent = null,
                                                            bool _raise_exceptions_for_gated_repo = false,
                                                            bool _raise_exceptions_for_missing_entries = false,
                                                            bool _raise_exceptions_for_connection_errors = false,
                                                            string _commit_hash = null,
                                                            Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            List<string> files = await cached_files(path_or_repo_id: path_or_repo_id,
                filenames: new List<string>() { filename },
                cache_dir: cache_dir,
                force_download: force_download,
                proxies: proxies,
                token: token,
                revision: revision,
                local_files_only: local_files_only,
                subfolder: subfolder,
                repo_type: repo_type,
                user_agent: user_agent,
                _raise_exceptions_for_gated_repo: _raise_exceptions_for_gated_repo,
                _raise_exceptions_for_missing_entries: _raise_exceptions_for_missing_entries,
                _raise_exceptions_for_connection_errors: _raise_exceptions_for_connection_errors,
                _commit_hash: _commit_hash
                );

            string file = files?.FirstOrDefault();

            return file;
        }

        /// <summary>
        /// Tries to locate a file in a local folder and repo, downloads and cache it if necessary.
        /// </summary>
        /// <param name="path_or_repo_id"></param>
        /// <param name="filename"></param>
        /// <param name="kwargs"></param>
        /// <returns>the resolved file (to the cache folder if downloaded from a repo).</returns>
        public static async Task<string> cached_file(string path_or_repo_id, string filename, Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            List<string> files = await cached_files(path_or_repo_id: path_or_repo_id,
                filenames: new List<string>() { filename },
                cache_dir: kwargs.GetValueOrDefault("cache_dir", null),
                force_download: kwargs.GetValueOrDefault("force_download", false),
                proxies: kwargs.GetValueOrDefault("proxies", null),
                token: kwargs.GetValueOrDefault("token", null),
                revision: kwargs.GetValueOrDefault("revision", null),
                local_files_only: kwargs.GetValueOrDefault("local_files_only", false),
                subfolder: kwargs.GetValueOrDefault("subfolder", "") ?? "",
                repo_type: kwargs.GetValueOrDefault("repo_type", null),
                user_agent: kwargs.GetValueOrDefault("user_agent", null),
                _raise_exceptions_for_gated_repo: kwargs.GetValueOrDefault("_raise_exceptions_for_gated_repo", true),
                _raise_exceptions_for_missing_entries: kwargs.GetValueOrDefault("_raise_exceptions_for_missing_entries", true),
                _raise_exceptions_for_connection_errors: kwargs.GetValueOrDefault("_raise_exceptions_for_connection_errors", true),
                _commit_hash: kwargs.GetValueOrDefault("_commit_hash", null)
                );

            string file = files?.FirstOrDefault();

            return file;
        }

        /// <summary>
        /// Tries to locate several files in a local folder and repo, downloads and cache them if necessary.
        /// </summary>
        /// <param name="path_or_repo_id"></param>
        /// <param name="filenames"></param>
        /// <param name="cache_dir"></param>
        /// <param name="force_download"></param>
        /// <param name="proxies"></param>
        /// <param name="token"></param>
        /// <param name="revision"></param>
        /// <param name="local_files_only"></param>
        /// <param name="subfolder"></param>
        /// <param name="repo_type"></param>
        /// <param name="user_agent"></param>
        /// <param name="_raise_exceptions_for_gated_repo"></param>
        /// <param name="_raise_exceptions_for_missing_entries"></param>
        /// <param name="_raise_exceptions_for_connection_errors"></param>
        /// <param name="_commit_hash"></param>       
        /// <returns>the resolved file (to the cache folder if downloaded from a repo).</returns>
        public static async Task<List<string>> cached_files(string path_or_repo_id, List<string> filenames,
                string cache_dir = null,
                bool force_download = false,
                Dictionary<string, string> proxies = null,
                dynamic token = null,
                dynamic revision = null,
                bool local_files_only = false,
                string subfolder = "",
                string repo_type = null,
                dynamic user_agent = null,
                bool _raise_exceptions_for_gated_repo = true,
                bool _raise_exceptions_for_missing_entries = true,
                bool _raise_exceptions_for_connection_errors = true,
                string _commit_hash = null)
        {
            if (constants.is_offline_mode() && !local_files_only)
            {
                LogHelper.LogInfo("Offline mode: forcing local_files_only=True");
                local_files_only = true;
            }

            if (subfolder is null)
            {
                subfolder = "";
            }

            var full_filenames = filenames.Select(item => Path.Combine(subfolder ?? "", item)).ToArray();

            var existing_files = new List<string>();

            foreach (var filename in full_filenames)
            {
                if (Directory.Exists(path_or_repo_id))
                {
                    var resolved_file = Path.Combine(path_or_repo_id, filename);

                    if (!File.Exists(resolved_file))
                    {
                        if (_raise_exceptions_for_missing_entries && filename != Path.Combine(subfolder, "config.json"))
                        {
                            var revision_ = revision == null ? "main" : revision;

                            throw new IOException($"{path_or_repo_id} does not appear to have a file named {filename}. Checkout {Environment.NewLine}'{HOST}/{path_or_repo_id}/tree/{revision_}' for available files.");
                        }
                        else
                        {
                            continue;
                        }
                    }

                    existing_files.Add(resolved_file);
                }
            }

            if (Directory.Exists(path_or_repo_id))
            {
                return existing_files != null && existing_files.Count > 0 ? existing_files : null;
            }

            if (cache_dir == null)
            {
                cache_dir = constants.HF_HUB_CACHE;
            }

            existing_files = new List<string>();
            int file_counter = 0;

            if (_commit_hash != null && !force_download)
            {
                foreach (var filename in full_filenames)
                {
                    // If the file is cached under that commit hash, we return it directly.
                    var resolved_file = file_download.try_to_load_from_cache(path_or_repo_id, filename, cache_dir: cache_dir, revision: _commit_hash, repo_type: repo_type);

                    if (resolved_file != null)
                    {
                        if (resolved_file != file_download.CACHED_NO_EXIST)
                        {
                            file_counter += 1;
                            existing_files.Add(resolved_file);
                        }
                        else if (!_raise_exceptions_for_missing_entries)
                        {
                            file_counter += 1;
                        }
                        else
                        {
                            throw new FileNotFoundException($"Could not locate {filename} inside {path_or_repo_id}.");
                        }
                    }
                }
            }

            // Either all the files were found, or some were _CACHED_NO_EXIST but we do not raise for missing entries
            if (file_counter == full_filenames.Length)
            {
                return existing_files.Count > 0 ? existing_files : null;
            }

            user_agent = await http_user_agent(user_agent);

            List<string> resolved_files = null;

            // download the files if needed
            try
            {
                if (full_filenames.Length == 1)
                {
                    // This is slightly better for only 1 file
                    await file_download.hf_hub_download(
                            path_or_repo_id,
                            filenames[0],
                            subfolder: string.IsNullOrEmpty(subfolder) ? "" : subfolder,
                            repo_type: repo_type,
                            revision: revision,
                            cache_dir: cache_dir,
                            user_agent: user_agent,
                            force_download: force_download,
                            //proxies: proxies, ////to do
                            token: token,
                            local_files_only: local_files_only
                        );
                }
                else
                {
                    await hf_api().snapshot_download(
                       path_or_repo_id,
                       allow_patterns: full_filenames,
                       repo_type: repo_type,
                       revision: revision,
                       cache_dir: cache_dir,
                       user_agent: user_agent,
                       force_download: force_download,
                       token: token,
                       local_files_only: local_files_only
                    );
                }
            }
            catch (Exception e)
            {
                // We cannot recover from them
                if (e is RepositoryNotFoundError && e is not GatedRepoError)
                {
                    throw new OSError($"{path_or_repo_id} is not a local folder and is not a valid model identifier " +
                        "listed on 'https://huggingface.co/models'\nIf this is a private repository, make sure to pass a token " +
                        "having permission to this repo either by logging in with `hf auth login` or by passing " +
                        "`token=<your_token>`");
                }
                else if (e is RevisionNotFoundError)
                {
                    throw new OSError($"{revision} is not a valid git identifier (branch name, tag name or commit id) that exists " +
                        "for this model name. Check the model page at " +
                        $"'https://huggingface.co/{path_or_repo_id}' for available revisions.");
                }
                else if (e is PermissionError)
                {
                    throw new OSError($"PermissionError when downloading {path_or_repo_id}. " +
                        "Check cache directory permissions. Common causes: 1) another user is downloading the same model (please wait); " +
                        "2) a previous download was canceled and the lock file needs manual removal.");
                }
                else if (e is ValueError)
                {
                    throw e;
                }

                // Now we try to recover if we can find all files correctly in the cache
                resolved_files = full_filenames.Select(item => _get_cache_file_to_return(path_or_repo_id, item, cache_dir, revision) as string).ToList();

                if (resolved_files.All(file => file is not null))
                {
                    return resolved_files;
                }

                // Raise based on the flags. Note that we will raise for missing entries at the very end, even when
                // not entering this Except block, as it may also happen when `snapshot_download` does not raise
                if (e is GatedRepoError)
                {
                    if (!_raise_exceptions_for_gated_repo)
                    {
                        return null;
                    }

                    throw new OSError("You are trying to access a gated repo.\nMake sure to have access to it at " +
                        $"https://huggingface.co/{path_or_repo_id}.\n{e.Message}");
                }
                else if (e is LocalEntryNotFoundError)
                {
                    if (!_raise_exceptions_for_connection_errors)
                    {
                        return null;
                    }
                    // Here we only raise if both flags for missing entry and connection errors are True (because it can be raised
                    // even when `local_files_only` is True, in which case raising for connections errors only would not make sense)
                    else if (_raise_exceptions_for_missing_entries)
                    {
                        throw new OSError($"We couldn't connect to '{constants.ENDPOINT}' to load the files, and couldn't find them in the" +
                            $" cached files.\nCheck your internet connection or see how to run the library in offline mode at" +
                            " 'https://huggingface.co/docs/transformers/installation#offline-mode'.");
                    }
                }
                // snapshot_download will not raise EntryNotFoundError, but hf_hub_download can. If this is the case, it will be treated
                // later on anyway and re-raised if needed
                else if (e is HfHubHTTPError && !(e is IEntryNotFoundError))
                {
                    if (!_raise_exceptions_for_connection_errors)
                    {
                        return null;
                    }

                    throw new OSError($"There was a specific connection error when trying to load {path_or_repo_id}:\n{e.Message}");
                }
                // Any other Exception type should now be re-raised, in order to provide helpful error messages and break the execution flow
                // (EntryNotFoundError will be treated outside this block and correctly re-raised if needed)
                else if (!(e is IEntryNotFoundError))
                {
                    throw e;
                }
            }

            resolved_files = full_filenames.Select(item => _get_cache_file_to_return(path_or_repo_id, item, cache_dir, revision) as string).ToList();

            // If there are any missing file and the flag is active, raise
            if (resolved_files.Any(item => item is null) && _raise_exceptions_for_missing_entries)
            {
                var missing_entries = full_filenames.Zip(resolved_files, (original, resolved) => new { original, resolved })
                                    .Where(item => item.resolved == null).Select(item => item.original).ToList();

                // Last escape
                if (resolved_files.Count == 1 && missing_entries[0] == Path.Combine(subfolder, "config.json"))
                {
                    return null;
                }

                // Now we raise for missing entries
                var revision_ = revision is null ? "main" : revision;

                var msg = missing_entries.Count == 1 ? $"a file named {missing_entries[0]}" : $"files named {missing_entries.ToArray().ToFridenlyString()}";

                throw new OSError($"{path_or_repo_id} does not appear to have {msg}. Checkout 'https://huggingface.co/{path_or_repo_id}/tree/{revision_}' for available files.");
            }

            // Remove potential missing entries (we can silently remove them at this point based on the flags)
            resolved_files = resolved_files.Where(item => item is not null).ToList();

            // Return `null` if the list is empty, coherent with other Exception when the flag is not active
            resolved_files = resolved_files.Count == 0 ? null : resolved_files;

            return resolved_files;
        }

        private static string _get_cache_file_to_return(string path_or_repo_id, string full_filename, string cache_dir = null,
                                                        dynamic revision = null, string repo_type = null)
        {
            // We try to see if we have a cached version (not up to date):
            var resolved_file = file_download.try_to_load_from_cache(path_or_repo_id, full_filename, cache_dir: cache_dir, revision: revision, repo_type: repo_type);

            if (resolved_file is not null && resolved_file != file_download.CACHED_NO_EXIST)
            {
                return resolved_file;
            }

            return null;
        }

        /// <summary>
        /// Formats a user-agent string with basic info about a request.
        /// </summary>
        /// <param name="user_agent"></param>
        /// <returns></returns>
        public static async Task<string> http_user_agent(dynamic user_agent = null)
        {
            var ua = $"transformers/{Initor.VERSION}; python/{Initor.PYTHON_VERSION}; session_id/{SESSION_ID}";

            ua += $"; torch/{HuggingFaceHubSharp.Initor.TORCH_VERSION}";

            if (constants.HF_HUB_DISABLE_TELEMETRY)
            {
                return ua + "; telemetry/off";
            }

            if (import_utils.is_training_run_on_sagemaker())
            {
                ua += "; " + string.Join("; ", (await define_sagemaker_information()).Select(item => $"{item.Key}/{item.Value}"));
            }

            // CI will set this value to True
            if (constants.ENV_VARS_TRUE_VALUES.Contains(Environment.GetEnvironmentVariable("TRANSFORMERS_IS_CI")))
            {
                ua += "; is_ci/true";
            }

            if (user_agent is Dictionary<string, dynamic> dict)
            {
                ua += "; " + string.Join("; ", dict.Select(item => $"{item.Key}/{item.Value}"));
            }
            else if (user_agent is string str)
            {
                ua += "; " + str;
            }

            return ua;
        }

        public static async Task<Dictionary<string, dynamic>> define_sagemaker_information()
        {
            dynamic dlc_container_used = null;
            dynamic dlc_tag = null;

            try
            {
                using (var client = new HttpClient())
                {
                    var instance_data = JsonConvert.DeserializeObject<Dictionary<string, dynamic>>(await client.GetFromJsonAsync<string>(Environment.GetEnvironmentVariable("ECS_CONTAINER_METADATA_URI"))); ////to do

                    dlc_container_used = instance_data["Image"];
                    dlc_tag = instance_data["Image"].Split(':')[1];
                }
            }
            catch (Exception ex)
            {

            }

            var sagemaker_params = JsonConvert.DeserializeObject<Dictionary<string, dynamic>>(Environment.GetEnvironmentVariable("SM_FRAMEWORK_PARAMS") ?? "{}");
            var runs_distributed_training = sagemaker_params.ContainsKey("sagemaker_distributed_dataparallel_enabled");

            var training_job_arn = Environment.GetEnvironmentVariable("TRAINING_JOB_ARN");
            var account_id = training_job_arn != null ? training_job_arn.Split(':')[4] : null;

            var sagemaker_object = new Dictionary<string, dynamic>()
            {
                {"sm_framework", Environment.GetEnvironmentVariable("SM_FRAMEWORK_MODULE") },
                {"sm_region", Environment.GetEnvironmentVariable("AWS_REGION") },
                {"sm_number_gpu", Environment.GetEnvironmentVariable("SM_NUM_GPUS")?? "0" },
                {"sm_number_cpu", Environment.GetEnvironmentVariable("SM_NUM_CPUS")?? "0" },
                {"sm_distributed_training", runs_distributed_training },
                {"sm_deep_learning_container", dlc_container_used },
                {"sm_deep_learning_container_tag", dlc_tag },
                {"sm_account_id", account_id }
            };

            return sagemaker_object;
        }

        /// <summary>
        /// List template files from a repo.
        /// A template is a jinja file located under the `additional_chat_templates/` folder.
        /// If working in offline mode or if internet is down, the method will list jinja template from the local cache - if any.
        /// </summary>
        /// <param name="repo_id"></param>
        /// <param name="local_files_only"></param>
        /// <param name="revision"></param>
        /// <param name="cache_dir"></param>
        /// <param name="token"></param>
        /// <returns></returns>
        public static async Task<List<string>> list_repo_templates(string repo_id, bool local_files_only, string revision = null, string cache_dir = null, dynamic token = null)
        {
            List<string> results = new List<string>();

            if (!local_files_only)
            {
                try
                {
                    List<RepoInfo> entries = await hf_api().list_repo_tree(
                         repo_id: repo_id,
                         revision: revision,
                         path_in_repo: CHAT_TEMPLATE_DIR,
                         recursive: false,
                         token: token);

                    string prefix = $"{CHAT_TEMPLATE_DIR}/";

                    foreach (var entry in entries.Where(item => item.path != null && item.path.EndsWith(".jinja")))
                    {
                        int index = entry.path.IndexOf(prefix);

                        results.Add(entry.path.Substring(index == 0 ? prefix.Length : 0));
                    }
                }
                catch (Exception ex) when (ex is GatedRepoError or RepositoryNotFoundError or RevisionNotFoundError)
                {
                    throw ex;  // valid errors => do not catch
                }
                catch (Exception ex) when (ex is HfHubHTTPError or OfflineModeIsEnabled or NetworkError)
                {
                    // # offline mode, internet down, etc. => try local files
                }
            }

            string snapshot_dir = null;

            // check local files
            try
            {
                snapshot_dir = await hf_api().snapshot_download(repo_id: repo_id, revision: revision, cache_dir: cache_dir, local_files_only: true);
            }
            catch (LocalEntryNotFoundError ex) // No local repo means no local files
            {
                return new List<string>();
            }

            string templates_dir = Path.Combine(snapshot_dir, CHAT_TEMPLATE_DIR);

            if (!Directory.Exists(templates_dir))
            {
                return new List<string>();
            }

            return new DirectoryInfo(templates_dir).GetFiles().Where(item => item.Name.EndsWith(".jinja")).Select(item => item.Name).ToList();
        }

        /// <summary>
        /// Extracts the commit hash from a resolved filename toward a cache file.
        /// </summary>
        /// <param name="resolved_file"></param>
        /// <param name="commit_hash"></param>
        /// <returns></returns>
        public static string extract_commit_hash(string resolved_file = null, string commit_hash = null)
        {
            if (resolved_file is null || commit_hash is not null)
            {
                return commit_hash;
            }

            resolved_file = resolved_file.Replace("\\", "/");

            var search = Regex.Match(resolved_file, @"snapshots/([^/]+)/");

            if (!search.Success)
            {
                return null;
            }

            commit_hash = search.Groups[1].Value;

            return Regex.IsMatch(commit_hash, file_download.REGEX_COMMIT_HASH) ? commit_hash : null;
        }

        /// <summary>
        /// Checks if a repo contains a given file without downloading it. Works for remote repos and local folders.
        /// 
        /// If offline mode is enabled, checks if the file exists in the cache.
        /// </summary>
        /// <param name="path_or_repo"></param>
        /// <param name="filename"></param>
        /// <param name="revision"></param>
        /// <param name="proxies"></param>
        /// <param name="token"></param>
        /// <param name="local_files_only"></param>
        /// <param name="cache_dir"></param>
        /// <param name="repo_type"></param>
        /// <param name="deprecated_kwargs"></param>
        /// <returns></returns>
        public static bool has_file(string path_or_repo, string filename, string revision = null, Dictionary<string, string> proxies = null,
            dynamic token = null, bool local_files_only = false, string cache_dir = null, string repo_type = null, Dictionary<string, dynamic> deprecated_kwargs = null)
        {
            // If path to local directory, check if the file exists
            if (Directory.Exists(path_or_repo))
            {
                return File.Exists(Path.Combine(path_or_repo, filename));
            }

            // Else it's a repo => let's check if the file exists in local cache or on the Hub

            // Check if file exists in cache
            // This information might be outdated so it's best to also make a HEAD call (if allowed).
            var cached_path = file_download.try_to_load_from_cache(repo_id: path_or_repo, filename: filename, revision: revision, repo_type: repo_type, cache_dir: cache_dir);

            var has_file_in_cache = cached_path is not null;

            // If local_files_only, don't try the HEAD call
            if (local_files_only)
            {
                return has_file_in_cache;
            }

            // Check if the file exists
            ////to do

            return false;
        }

        public static bool has_file(string path_or_repo, string filename, Dictionary<string, dynamic> kwargs = null, Dictionary<string, dynamic> deprecated_kwargs = null)
        {
            return has_file(path_or_repo, filename, revision: kwargs.get<string>("revision"),
                            proxies: kwargs.get<Dictionary<string, string>>("proxies"),
                            token: kwargs.get<dynamic>("token"),
                            cache_dir: kwargs.get<string>("cache_dir"),
                            local_files_only: kwargs.get<bool>("local_files_only", false),
                            deprecated_kwargs: deprecated_kwargs);
        }

        /// <summary>
        /// For a given model:
        /// - download and cache all the shards of a sharded checkpoint if `pretrained_model_name_or_path` is a model ID on the Hub.
        /// - returns the list of paths to all the shards, as well as some metadata.
        /// </summary>
        /// <param name="pretrained_model_name_or_path"></param>
        /// <param name="index_filename"></param>
        /// <param name="cache_dir"></param>
        /// <param name="force_download"></param>
        /// <param name="proxies"></param>
        /// <param name="local_files_only"></param>
        /// <param name="token"></param>
        /// <param name="user_agent"></param>
        /// <param name="revision"></param>
        /// <param name="subfolder"></param>
        /// <param name="_commit_hash"></param>        
        /// <param name="deprecated_kwargs"></param>
        /// <returns></returns>
        public static async Task<(List<string>, Dictionary<string, dynamic>)> get_checkpoint_shard_files(string pretrained_model_name_or_path, string index_filename, string cache_dir = null,
            bool force_download = false, Dictionary<string, string> proxies = null, bool local_files_only = false, dynamic token = null, Dictionary<string, dynamic> user_agent = null,
            string revision = null, string subfolder = "", string _commit_hash = null, Dictionary<string, dynamic> deprecated_kwargs = null)
        {
            if (!File.Exists(index_filename))
            {
                throw new ValueError($"Can't find a checkpoint index ({index_filename}) in {pretrained_model_name_or_path}.");
            }

            var index = FileHelper.ReadFileAsJson(index_filename, System.Text.Encoding.Default);
            var weight_map = index["weight_map"] as Dictionary<string, string>; ////to do
            var shard_filenames = weight_map.Values.OrderBy(item => item).ToList();
            var sharded_metadata = index["metadata"] as Dictionary<string, dynamic>;
            sharded_metadata["all_checkpoint_keys"] = weight_map.Keys.ToList();
            sharded_metadata["weight_map"] = weight_map.clone();

            // First, let's deal with local folder.
            if (Directory.Exists(pretrained_model_name_or_path))
            {
                shard_filenames = shard_filenames.Select(item => Path.Combine(pretrained_model_name_or_path, subfolder, item)).ToList();
                return (shard_filenames, sharded_metadata);
            }

            // At this stage pretrained_model_name_or_path is a model identifier on the Hub. Try to get everything from cache,
            // or download the files
            var cached_filenames = await cached_files(
                                pretrained_model_name_or_path,
                                shard_filenames,
                                cache_dir: cache_dir,
                                force_download: force_download,
                                proxies: proxies,
                                local_files_only: local_files_only,
                                token: token,
                                user_agent: user_agent,
                                revision: revision,
                                subfolder: subfolder,
                                _commit_hash: _commit_hash
                            );

            return (cached_filenames, sharded_metadata);
        }
    }
}
