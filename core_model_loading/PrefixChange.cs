using PyException.common;

namespace TransformersSharp.core_model_loading
{
    /// <summary>
    /// Special case of WeightRenaming, used to simplify adding/removing full parts of a weight name. The regexes
    /// that are needed for such operations are complex, so this is a much easier API for such cases.
    /// </summary>
    public class PrefixChange : WeightRenaming
    {
        public string prefix_to_add { get; set; }
        public string prefix_to_remove { get; set; }
        public string model_prefix { get; set; }


        public PrefixChange(string prefix_to_add = null, string prefix_to_remove = null, string model_prefix = null) : base("", "")
        {
            if ((prefix_to_add is null) ^ (prefix_to_remove is not null))
            {
                throw new ValueError("You must provide only one of `prefix_to_add` and `prefix_to_remove`");
            }

            this.prefix_to_add = prefix_to_add;
            this.prefix_to_remove = prefix_to_remove;
            this.model_prefix = model_prefix is null ? "" : model_prefix;
            var prefix = this.model_prefix != "" ? $@"{this.model_prefix}\." : "";

            if (prefix_to_add is not null)
            {
                // We use a lookbehind to avoid adding the prefix if we detect that it's already present
                this.source_patterns = new List<string>() {  $@"^{prefix}(?:(?!{prefix_to_add}\.))(.+)$"};
                this.target_patterns = new List<string>() {  $@"{prefix}{prefix_to_add}\.\1"};
            }
            else
            {
                this.source_patterns = new List<string>() { $@"^{prefix}{prefix_to_remove}\.(.+)$"} ;
                this.target_patterns = new List<string>() { $@"{prefix}\1" };
            }

            this.Init();
        }
    }
}
