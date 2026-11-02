namespace TransformersSharp.Model
{
    public class ProcessingKwargs : Dictionary<string, dynamic>
    {
        public TextKwargs text_kwargs { get; set; }
        public ImagesKwargs images_kwargs { get; set; }
        public VideosKwargs videos_kwargs { get; set; }
        public AudioKwargs audio_kwargs { get; set; }
    }
}
