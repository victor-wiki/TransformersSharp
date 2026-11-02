using HuggingFaceHubSharp;
using HuggingFaceHubSharp.Model;
using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;
using TransformersSharp.utils;

namespace TransformersSharp.conversion
{
    public class safetensors_conversion
    {
        public static async Task<(string, string, bool)> auto_conversion(string pretrained_model_name_or_path, bool ignore_errors_during_conversion = false,
            string safe_weights_name = "model.safetensors", string safe_weights_index_name = "model.safetensors.index.json", Dictionary<string, dynamic> cached_file_kwargs = null)
        {
            try
            {
                var api = new HfApi(token: cached_file_kwargs.get<dynamic>("token"), headers: new Dictionary<string, string> { { "user-agent", await hub.http_user_agent() } });
                var sha = await get_conversion_pr_reference(api, pretrained_model_name_or_path, cached_file_kwargs);

                if (sha is null)
                {
                    return (null, null, false);
                }

                cached_file_kwargs["revision"] = sha;
                cached_file_kwargs.Remove("_commit_hash");

                // This is an additional HEAD call that could be removed if we could infer sharded/non-sharded from the PR
                // description.
                var sharded = await api.file_exists(pretrained_model_name_or_path, safe_weights_index_name, revision: sha, token: cached_file_kwargs.get<dynamic>("token"));

                var filename = sharded ? safe_weights_index_name : safe_weights_name;

                string resolved_archive_file = await hub.cached_file(pretrained_model_name_or_path, filename, kwargs: cached_file_kwargs.clone());

                return (resolved_archive_file, sha, sharded);
            }
            catch (Exception ex)
            {
                if (!ignore_errors_during_conversion)
                {
                    throw ex;
                }
            }

            return (null, null, false);
        }

        public static async Task<string> get_conversion_pr_reference(HfApi api, string model_id, Dictionary<string, dynamic> kwargs)
        {
            var @private = (await api.model_info(model_id)).@private;

            LogHelper.LogInfo("Attempting to create safetensors variant");

            var pr_title = "Adding `safetensors` variant of this model";
            var token = kwargs.get<dynamic>("token");

            // This looks into the current repo's open PRs to see if a PR for safetensors was already open. If so, it
            // returns it. It checks that the PR was opened by the bot and not by another user so as to prevent
            // security breaches.
            var pr = await previous_pr(api, model_id, pr_title, token: token);

            if (pr is null || (@private != true && pr.author != "SFconvertbot"))
            {
                spawn_conversion(token, @private ?? false, model_id);

                pr = await previous_pr(api, model_id, pr_title, token: token);
            }
            else
            {
                LogHelper.LogInfo("Safetensors PR exists");
            }

            if (pr is null)
            {
                throw new OSError("Could not create safetensors conversion PR. The repo does not appear to have a file named pytorch_model.bin or model.safetensors." +
                    "If you are loading with variant, use `use_safetensors=False` to load the original model.");
            }

            var sha = $"refs/pr/{pr.num}";

            return sha;
        }

        public static async Task<Discussion> previous_pr(HfApi api, string model_id, string pr_title, string token)
        {
            var main_commit = (await api.list_repo_commits(model_id, token: token))[0].commit_id;

            foreach (var discussion in await api.get_repo_discussions(repo_id: model_id, token: token))
            {
                if (discussion.title == pr_title && discussion.status == "open" && discussion.is_pull_request)
                {
                    var commits = await api.list_repo_commits(model_id, revision: discussion.git_reference, token: token);

                    if (main_commit == commits[1].commit_id)
                    {
                        return discussion;
                    }
                }
            }

            return null;
        }

        public static dynamic spawn_conversion(string token, bool @private, string model_id)
        {
            LogHelper.LogInfo("Attempting to convert .bin model on the fly to safetensors.");

            var safetensors_convert_space_url = "https://safetensors-convert.hf.space";
            var sse_url = $"{safetensors_convert_space_url}/call/run";

            return null; ////to do
        }
    }
}
