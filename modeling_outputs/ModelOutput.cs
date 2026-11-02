namespace TransformersSharp.modeling_outputs
{
    /// <summary>
    /// Base class for all model outputs as dataclass. Has a `__getitem__` that allows indexing by integer or slice (like a
    /// tuple) or strings(like a dictionary) that will ignore the `None` attributes.Otherwise behaves like a regular
    /// python dictionary.
    /// </summary>
    public class ModelOutput: OrderedDictionary<string,dynamic>
    {

    }
}
