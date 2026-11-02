using SharpUtility.Extension;
using SharpUtility.Helper;
using TransformersSharp.Model;
using TransformersSharp.utils;

namespace TransformersSharp.integrations
{
    public class PeftAdapterMixin
    {
        public static async Task<(string, string, Dictionary<string, dynamic>)> maybe_load_adapters(string pretrained_model_name_or_path, DownloadKwargs download_kwargs, Dictionary<string, dynamic> adapter_kwargs)
        {
            if (pretrained_model_name_or_path is null || !import_utils.is_peft_available())
            {
                return (null, pretrained_model_name_or_path, adapter_kwargs);
            }

            var token = download_kwargs.token;

            string resolved_config_file = null;

            if (download_kwargs.commit_hash is null)
            {
                resolved_config_file = await hub.cached_file(pretrained_model_name_or_path,
                                        UtilsInitor.CONFIG_NAME,
                                        cache_dir: download_kwargs.cache_dir,
                                        force_download: download_kwargs.force_download,
                                        proxies: download_kwargs.proxies,
                                        local_files_only: download_kwargs.local_files_only,
                                        token: token,
                                        revision: download_kwargs.revision,
                                        subfolder: download_kwargs.subfolder,
                                        _raise_exceptions_for_gated_repo: false,
                                        _raise_exceptions_for_missing_entries: false,
                                        _raise_exceptions_for_connection_errors: false);

                download_kwargs.commit_hash = hub.extract_commit_hash(resolved_config_file, null);
            }

            var _adapter_model_path = adapter_kwargs.pop("_adapter_model_path", null);

            var token_from_adapter_kwargs = adapter_kwargs.pop("token", null);

            if (_adapter_model_path is null)
            {
                var peft_kwargs = adapter_kwargs.clone();

                foreach (var arg_name in ArrayHelper.GetArray("cache_dir", "proxies", "subfolder")) //don't override revision
                {
                    if (!peft_kwargs.ContainsKey(arg_name))
                    {
                        peft_kwargs[arg_name] = download_kwargs.arg_name;
                    }
                }

                peft_kwargs["_commit_hash"] = download_kwargs.commit_hash;
                peft_kwargs["force_download"] = download_kwargs.force_download;
                peft_kwargs["local_files_only"] = download_kwargs.local_files_only;
                peft_kwargs["token"] = token ?? token_from_adapter_kwargs;

                _adapter_model_path = peft_utils.find_adapter_config_file(pretrained_model_name_or_path,
                    cache_dir: peft_kwargs.get<string>("cache_dir"),
                    force_download: peft_kwargs.get<bool>("force_download"),
                    proxies: peft_kwargs.get<Dictionary<string, string>>("proxies"),
                    token: peft_kwargs.get<dynamic>("token"),
                    revision: peft_kwargs.get<string>("revision"),
                    local_files_only: peft_kwargs.get<bool>("local_files_only"),
                    subfolder: peft_kwargs.get<string>("subfolder") ?? "",
                    _commit_hash: peft_kwargs.get<string>("_commit_hash")
                 );
            }

            if (_adapter_model_path is not null && File.Exists(_adapter_model_path))
            {
                _adapter_model_path = pretrained_model_name_or_path;

                if (!File.Exists(pretrained_model_name_or_path) || !File.Exists(Path.Combine(pretrained_model_name_or_path, UtilsInitor.CONFIG_NAME)))
                {
                    pretrained_model_name_or_path = FileHelper.ReadFileAsJson(_adapter_model_path)["base_model_name_or_path"];
                }
            }

            return (_adapter_model_path, pretrained_model_name_or_path, adapter_kwargs);
        }
    }
}
