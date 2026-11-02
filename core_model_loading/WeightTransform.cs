using PyException.common;
using SharpUtility.Extension;
using System.Text.RegularExpressions;
using TorchSharp;
using TransformersSharp.configuration_utils;
using TransformersSharp.Model;
using TransformersSharp.modeling_utils;
using TransformersSharp.quantizers;

namespace TransformersSharp.core_model_loading
{
    public class WeightTransform
    {
        private List<string> _original_source_patterns = null;
        private List<string> _original_target_patterns = null;
        private bool _was_used = false;

        public List<string> source_patterns { get; set; }
        public List<string> target_patterns { get; set; }
        public dynamic distributed_operation { get; set; }
        public ConversionOps quantization_operation { get; set; }
        public Dictionary<string, List<Task<torch.Tensor>>> collected_tensors { get; set; }
        public Dictionary<string, HashSet<string>> layer_targets { get; set; }
        public string scope_prefix { get; set; }
        public string base_model_prefix { get; set; }
        public string compiled_sources { get; set; }

        public WeightTransform() { }

        public WeightTransform(List<string> source_patterns, List<string> target_patterns)
        {
            this.source_patterns = source_patterns;
            this.target_patterns = target_patterns;
        }

        public virtual void Init()
        {
            if (this.source_patterns == null || this.target_patterns == null)
            {
                return;
            }

            // Those are needed to be able to reverse correctly the transform, as the patterns may be processed
            this._original_source_patterns = this.source_patterns.ToList();
            this._original_target_patterns = this.target_patterns.ToList();

            // Init fields that will be used during conversion
            this.distributed_operation = null;
            this.quantization_operation = null;
            this.collected_tensors = new Dictionary<string, List<Task<torch.Tensor>>>();
            this.layer_targets = new Dictionary<string, HashSet<string>>();

            // Flag to notice if the Transform was used
            this._was_used = false;

            // Optional scope_prefix/base_model_prefix. When used, the transform will only match and apply to keys containing
            // either `base_model_prefix.scope_prefix.` or `scope_prefix.` prefixes
            this.scope_prefix = null;
            this.base_model_prefix = null;

            // We need to process a few exceptions here when instantiating the reverse mapping (i.e. the targets become
            // sources, and sources become targets). The issues lie in the sources usually, so here we need to check the
            // targets for the reversed mapping

            // Process target_patterns: detect capturing groups and replace with \1
            // Store the original capturing group patterns for reverse mapping
            var target_capturing_groups = new List<string>();

            for (var k = 0; k < this.target_patterns.Count; k++)
            {
                var pattern = this.target_patterns[k];
                var result = CoreModelLoading.process_target_pattern(pattern);

                target_patterns[k] = result.Item1;
                var captured_group = result.Item2;

                if (captured_group is not null)
                {
                    target_capturing_groups.Add(captured_group);
                }
            }

            // Validate that we only have one unique capturing group pattern across all targets
            // This ensures deterministic reverse mapping when sources have \1 backreferences
            var unique_capturing_groups = target_capturing_groups.ToHashSet();

            if (unique_capturing_groups.Count > 1)
            {
                throw new ValueError($"Multiple different capturing groups found in target_patterns: {unique_capturing_groups}. " +
                    "All target patterns must use the same capturing group pattern.");
            }

            var unique_capturing_group = unique_capturing_groups.Count > 0 ? unique_capturing_groups.pop() : null;

            // We also need to check capturing groups in the sources during reverse mapping (e.g. timm_wrapper, sam3)
            for (var i = 0; i < this.source_patterns.Count; i++)
            {
                var pattern = this.source_patterns[i];

                // Replace capturing groups
                if (pattern.Contains(@"\1"))
                {
                    if (unique_capturing_group is null)
                    {
                        throw new ValueError($"Source pattern '{pattern}' contains \\1 backreference, but no capturing groups " +
                            "found in target_patterns.");
                    }

                    // Use the unique capturing group from target_patterns for all sources
                    pattern = pattern.Replace(@"\1", unique_capturing_group);
                }

                // Potentially process a bit more for consistency - only if they are consistent pairs, i.e. the length is the same
                if (this.source_patterns.Count == this.target_patterns.Count)
                {
                    pattern = CoreModelLoading.process_source_pattern(pattern, this._original_target_patterns[i]);
                }

                this.source_patterns[i] = pattern;
            }

            // Construct the regex we will use to rename keys from the sources to the targets
            var branches = new List<string>();

            var j = 0;

            foreach (var source_pattern in source_patterns)
            {
                var group_name = $"g{j}";
                var pattern = source_pattern.Replace("*.", @".*\.");

                branches.Add($"(?<{group_name}>{pattern})");

                j++;
            }

            this.compiled_sources = string.Join("|", branches);
        }

        /// <summary>
        /// Return a tuple (renamed_key, source_pattern_producing_the_match).
        /// Try renaming `source_key` according to the source and target patterns of the current WeightTransform.
        /// In case of a one-to-many transform, i.e. we have several target patterns, the matching source pattern
        /// will be replaced by the first of all the target patterns (they are then correctly expanded in the Operations).
        /// </summary>
        /// <param name="source_key"></param>
        /// <returns></returns>
        public (string renamed_key, string source_pattern) rename_source_key(string source_key)
        {
            var matched = this._scoped_match(source_key);

            if (matched is null)
            {
                return (source_key, null);
            }

            var prefix_dot = matched.Value.prefix_dot;
            var key_to_match = matched.Value.key_to_match;
            var match_object = matched.Value.match_object;

            // We have a match, so the Transform was used
            this._was_used = true;

            // Find the source that produced the match (it's the first group that matched, as the search stops after first branch match)
            string matching_group_name = null; // next(name for name, val in match_object.groupdict().items() if val is not None) ////to do

            var source_pattern_that_matched = this.source_patterns[int.Parse(matching_group_name.Substring(1))];

            // If we matched, we always replace with the first target pattern, in case we have several (one to many transform)
            var replacement = this.target_patterns[0];

            // Allow capturing groups in patterns, i.e. to add a prefix to all keys (e.g. timm_wrapper, sam3)
            if (replacement.Contains(@"\1"))
            {
                // The index of the internal group we need to replace is the index of the matched named group as it comes
                // inside that matched named group
                var replaced_group_idx = -1; // this.compiled_sources.groupindex[matching_group_name] + 1; ////to do
                replacement = null; // replacement.Replace(@"\1", match_object.group(replaced_group_idx)); ////to do
            }

            var renamed_key = key_to_match.Replace(match_object.Groups[1].Value, replacement);

            if (prefix_dot is not null)
            {
                renamed_key = prefix_dot + renamed_key;
            }

            return (renamed_key, source_pattern_that_matched);
        }

        /// <summary>
        /// Strip `scope_prefix` (if any) from `source_key`, then match `compiled_sources` against the
        /// remaining suffix.
        /// </summary>
        /// <param name="source_key"></param>
        /// <returns></returns>
        private (string prefix_dot, string key_to_match, Match match_object)? _scoped_match(string source_key)
        {
            var key_to_match = source_key;
            string prefix = null;

            if (this.scope_prefix is not null)
            {
                var scope_prefix = this.scope_prefix != "" ? $"{this.scope_prefix}." : "";
                var base_model_prefix = this.base_model_prefix != "" ? $"{this.base_model_prefix}." : "";

                // First, try to match the longest sequence, i.e. base_model_prefix + scope_prefix
                if (source_key.StartsWith(base_model_prefix + scope_prefix))
                {
                    prefix = base_model_prefix + scope_prefix;
                }
                // Then, try to strip the base_model_prefix, in case we load a ForXXX model from BaseModel weights
                else if (source_key.StartsWith(scope_prefix))
                {
                    prefix = scope_prefix;
                }
                else
                {
                    return null;
                }

                key_to_match = source_key.RemovePrefix(prefix);
            }

            var match_object = Regex.Match(key_to_match, this.compiled_sources);

            if (!match_object.Success)
            {
                return null;
            }

            return (prefix, key_to_match, match_object);
        }

        public void add_tensor(string target_key, string source_key, string source_pattern, Task<torch.Tensor> future)
        {
            if (!this.collected_tensors.ContainsKey(source_pattern))
            {
                this.collected_tensors.Add(source_pattern, new List<Task<torch.Tensor>>() { future });
            }
            else
            {
                this.collected_tensors[source_pattern].Add(future);
            }

            if (!this.layer_targets.ContainsKey(target_key))
            {
                this.layer_targets.Add(target_key, new HashSet<string>() { source_key });
            }
            else
            {
                this.layer_targets[target_key].Add(source_key);
            }
        }

        public async virtual Task<Dictionary<string, List<torch.Tensor>>> convert(string layer_name, PreTrainedModel model = null, PreTrainedConfig config = null, HfQuantizer hf_quantizer = null, LoadStateDictInfo loading_info = null)
        {
            throw new NotImplementedException();
        }

        /// <summary>
        /// Materialize all the tensors that were saved in `this.collected_tensors`. This function removes them from the
        /// internal attribute to avoid keeping them in memory during the different `this.convert` operations, and return
        /// a new dictionary (otherwise we use more memory than needed during loading).
        /// </summary>
        /// <returns></returns>
        public async Task<Dictionary<string, List<torch.Tensor>>> materialize_tensors()
        {
            var collected_tensors = new Dictionary<string, List<torch.Tensor>>();

            foreach (var key in this.collected_tensors.Keys)
            {
                // Remove from internal attribute
                var tasks = this.collected_tensors.pop(key);

                List<torch.Tensor> tensors = new List<torch.Tensor>();

                foreach (var task in tasks)
                {
                    if (task != null)
                    {
                        task.Start();

                        await task;

                        torch.Tensor tensor = task.Result;

                        tensors.Add(tensor);
                    }
                }

                // Add them to the new dictionary
                collected_tensors[key] = tensors;
            }

            return collected_tensors;
        }

        /// <summary>
        /// Return whether the current Transform matched any weights during loading/saving. This is needed as some
        /// weight renaming transforms are not bijective, i.e. if we drop/add full parts of a name with PrefixChange, we
        /// lose some information that we cannot get back if we don't know if the Transform was used before already (say we
        /// have a prefix to drop, we need to know whether the checkpoints we loaded before contained the said prefix or not
        /// before adding it back, or not, during saving).
        /// </summary>
        /// <returns></returns>
        public bool was_used()
        {
            return this._was_used;
        }
    }
}
