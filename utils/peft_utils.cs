namespace TransformersSharp.utils
{
    public class peft_utils
    {
        public const string ADAPTER_CONFIG_NAME = "adapter_config.json";

        /// <summary>
        /// Simply checks if the model stored on the Hub or locally is an adapter model or not, return the path of the adapter
        /// config file if it is, None otherwise.
        /// </summary>
        /// <param name="model_id"></param>
        /// <param name="cache_dir"></param>
        /// <param name="force_download"></param>
        /// <param name="proxies"></param>
        /// <param name="token"></param>
        /// <param name="revision"></param>
        /// <param name="local_files_only"></param>
        /// <param name="subfolder"></param>
        /// <param name="_commit_hash"></param>
        /// <returns></returns>
        public static async Task<string> find_adapter_config_file(string model_id,
                                                    string cache_dir = null,
                                                    bool force_download = false,
                                                    Dictionary<string, string> proxies = null,
                                                    dynamic token = null,
                                                    string revision = null,
                                                    bool local_files_only = false,
                                                    string subfolder = "",
                                                    string _commit_hash = null)
        {
            string adapter_cached_filename = null;

            if (model_id is null)
            {
                return null;
            }
            else if (Directory.Exists(model_id))
            {
                var di = new DirectoryInfo(model_id);

                var list_remote_files = di.GetDirectories().Select(item => item.FullName).Union(di.GetFiles().Select(item => item.FullName)).ToArray();

                if (list_remote_files.Contains(ADAPTER_CONFIG_NAME))
                {
                    adapter_cached_filename = Path.Combine(model_id, ADAPTER_CONFIG_NAME);
                }
            }
            else
            {
                adapter_cached_filename = await hub.cached_file(
                    model_id,
                    ADAPTER_CONFIG_NAME,
                    cache_dir: cache_dir,
                    force_download: force_download,
                    proxies: proxies,
                    token: token,
                    revision: revision,
                    local_files_only: local_files_only,
                    subfolder: subfolder,
                    _commit_hash: _commit_hash,
                    _raise_exceptions_for_gated_repo: false,
                    _raise_exceptions_for_missing_entries: false,
                    _raise_exceptions_for_connection_errors: false
                    );
            }

            return adapter_cached_filename;
        }
    }
}
