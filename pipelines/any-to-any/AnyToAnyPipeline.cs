using System;
using System.Collections.Generic;
using System.Text;
using TransformersSharp.pipelines.@base;
using TransformersSharp.tokenization;

namespace TransformersSharp.pipelines.any_to_any
{
    public class AnyToAnyPipeline : Pipeline
    {

        protected override bool _load_processor { get; set; } = true;
        protected override bool _load_image_processor { get; set; } = false;
        protected override bool _load_feature_extractor { get; set; } = false;
        protected override bool _load_tokenizer { get; set; } = false;
        protected override bool _pipeline_calls_generate { get; set; } = true;

        public AnyToAnyPipeline(List<dynamic> args = null, Dictionary<string, dynamic> kwargs =null):base(kwargs)
        {

        }
    }
}
