using System;
using System.Collections.Generic;
using System.Text;

namespace TransformersSharp.models.auto.video_processing_auto
{
    /// <summary>
    /// This is a generic video processor class that will be instantiated as one of the video processor classes of the
    /// library when created with the [`AutoVideoProcessor.from_pretrained`] class method.
    /// </summary>
    public class AutoVideoProcessor
    {
        public static async Task<dynamic> from_pretrained(string pretrained_model_name_or_path, List<dynamic> inputs = null, Dictionary<string, dynamic> kwargs = null)
        {
            return null; ////to do
        }
    }
}
