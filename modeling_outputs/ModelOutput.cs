namespace TransformersSharp.modeling_outputs
{
    /// <summary>
    /// Base class for all model outputs as dataclass. Has a `__getitem__` that allows indexing by integer or slice (like a
    /// tuple) or strings(like a dictionary) that will ignore the `None` attributes.Otherwise behaves like a regular
    /// python dictionary.
    /// </summary>
    public class ModelOutput : OrderedDictionary<string, dynamic>
    {
        public ModelOutput() { }

        public ModelOutput(OrderedDictionary<string, dynamic> dict)
        {
            foreach (var item in dict)
            {
                this.Add(item.Key, item.Value);
            }
        }

        /// <summary>
        /// Convert this to a tuple containing all the attributes/keys that are not `None`.
        /// </summary>
        /// <returns></returns>
        public List<dynamic> to_tuple()
        {
            return this.Keys.Select(k => this[k]).ToList();
        }
    }
}
