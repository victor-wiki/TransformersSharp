using System;
using System.Collections.Generic;
using System.Text;
using TransformersSharp.pipelines.@base;
using TransformersSharp.tokenization;

namespace TransformersSharp.pipelines.audio_classification
{
    /// <summary>
    /// Audio classification pipeline using any `AutoModelForAudioClassification`. This pipeline predicts the class of a
    /// raw waveform or an audio file. In case of an audio file, ffmpeg should be installed to support multiple audio
    /// formats.
    /// </summary>
    public class AudioClassificationPipeline: Pipeline
    {
        protected override bool _load_processor { get; set; } = false;
        protected override bool _load_image_processor { get; set; } = false;
        protected override bool _load_feature_extractor { get; set; } = true;
        protected override bool _load_tokenizer { get; set; } = false;


    }
}
