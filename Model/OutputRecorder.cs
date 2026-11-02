using nn = TorchSharp.torch.nn;

namespace TransformersSharp.Model
{
    /// <summary>
    /// Configuration for recording outputs from a model via hooks.
    /// </summary>
    public class OutputRecorder
    {
        public Type target_class { get; set; }
        public int index { get; set; }
        public string layer_name { get; set; }
        public string class_name { get; set; }
        public bool capture_initial_hidden_state { get; set; } = true;
    }
}
