using PyException.common;

namespace TransformersSharp.core_model_loading
{
    /// <summary>
    /// Applies a list of paired WeightRenaming transforms, activated lazily by the first ("guard")
    /// source pattern.  Use this when two renames share an intermediate name (e.g. `norm0→norm1`
    /// and `norm1→norm2`) so that loading an already - converted checkpoint(which has `norm1`
    /// and `norm2` but no `norm0`) does not incorrectly re-apply the renames.
    /// </summary>
    public class GroupWeightRename : WeightRenaming
    {
        public GroupWeightRename() { }

        public GroupWeightRename(List<string> source_patterns, List<string> target_patterns) : base(source_patterns, target_patterns)
        {
            if (source_patterns.Count != target_patterns.Count)
            {
                throw new ValueError("GroupWeightRename requires N:N length matching, but found " +
                    $"len(source_patterns)={source_patterns.Count} != len(target_patterns)={target_patterns.Count}");
            }
        }
    }
}
