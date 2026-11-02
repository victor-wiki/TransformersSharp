namespace TransformersSharp.Model
{
    public class AudioKwargs
    {
        public int? sampling_rate { get; set; }
        public dynamic raw_speech { get; set; }
        public dynamic padding { get; set; }
        public int? max_length { get; set; }
        public dynamic truncation { get; set; }
        public int? pad_to_multiple_of { get; set; }
        public bool? return_attention_mask { get; set; }
        public dynamic device { get; set; }
        public dynamic return_tensors { get; set; }
        string load_audio_backend { get; set; }
    }
}
