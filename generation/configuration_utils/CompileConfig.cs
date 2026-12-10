using Newtonsoft.Json;

namespace TransformersSharp.generation.configuration_utils
{
    /// <summary>
    /// Class that holds arguments relative to `torch.compile` behavior, when using automatic compilation in `generate`.
    /// See [`torch.compile`](https://pytorch.org/docs/stable/generated/torch.compile.html) for more details on the arguments.
    /// </summary>
    public class CompileConfig
    {
        // Used to flag our `generate` call to compile on e.g. CPU. Often not optimal, but useful for testing purposes.
        internal bool? _compile_all_devices;

        public bool fullgraph { get; set; }
        public bool? dynamic { get; set; }
        public dynamic backend { get; set; } = "inductor";
        public string mode { get; set; } = "reduce-overhead";
        public Dictionary<string, dynamic> options { get; set; }

        /// <summary>
        /// Serializes this instance to a Python dictionary.
        /// </summary>
        /// <returns></returns>
        public Dictionary<string, dynamic> to_dict()
        {
            return JsonConvert.DeserializeObject<Dictionary<string, dynamic>>(JsonConvert.SerializeObject(this));
        }
    }
}
