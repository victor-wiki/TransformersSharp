using SharpUtility.Extension;
using SharpUtility.Helper;
using System;
using System.Collections.Generic;
using System.Text;
using TorchSharp;
using TorchSharp.Data;
using TorchSharp.Modules;
using TransformersSharp.feature_extraction_utils;
using TransformersSharp.image_processing_utils;
using TransformersSharp.modeling_outputs;
using TransformersSharp.modeling_utils;
using TransformersSharp.pipelines.pt_utils;
using TransformersSharp.processing_utils;
using TransformersSharp.tokenization_utils;
using TransformersSharp.video_processing_utils;
using static Tensorboard.CostGraphDef.Types;
using static TorchSharp.torch;
using static TorchSharp.torch.utils.data;

namespace TransformersSharp.pipelines.@base
{
    public class ChunkPipeline:Pipeline
    {
        public ChunkPipeline(Dictionary<string, dynamic> kwargs = null) : base(kwargs: kwargs)
        {

        }

        public ChunkPipeline(PreTrainedModel model, PreTrainedTokenizerBase tokenizer = null, SequenceFeatureExtractor feature_extractor = null,
                        BaseImageProcessor image_processor = null, BaseVideoProcessor video_processor = null, ProcessorMixin processor = null,
                        string task = "", object device = null, bool binary_output = false, Dictionary<string, dynamic> kwargs = null)
            :base(model: model, tokenizer: tokenizer, feature_extractor: feature_extractor, image_processor: image_processor, video_processor: video_processor,
                 processor: processor, device: device, task: task, binary_output: binary_output, kwargs: kwargs)
          
        {
            
        }

        public override PipelineIterator get_iterator(dynamic inputs, int num_workers, int batch_size,
                  Dictionary<string,dynamic> preprocess_params, Dictionary<string, dynamic> forward_params, Dictionary<string, dynamic> postprocess_params)
        {
            if(!Environment.GetEnvironmentVariables().Contains("TOKENIZERS_PARALLELISM"))
            {
                LogHelper.LogInfo("Disabling tokenizer parallelism, we're using DataLoader multithreading already");

                Environment.SetEnvironmentVariable("TOKENIZERS_PARALLELISM", "false");
            }

            if(num_workers > 1)
            {
                LogHelper.LogWarnning("For ChunkPipeline using num_workers>0 is likely to result in errors since everything is iterable," +
                    " setting `num_workers=1` to guarantee correctness.");

                num_workers = 1;
            }

            Delegate preprocessDelegate = this.preprocess;

            torch_utils.data.Dataset<dynamic> dataset = new PipelineChunkIterator(inputs as List<dynamic>, preprocessDelegate, kwargs: preprocess_params);

            // TODO hack by collating feature_extractor and image_processor
            var feature_extractor = this.feature_extractor is not null ? this.feature_extractor : this.image_processor;
            Delegate no_collate_fn = @base.Utils.no_collate_fn;
            var collate_fn = batch_size == 1 ? no_collate_fn : @base.Utils.pad_collate_fn(this.tokenizer, feature_extractor);
          
            var dataloader = new torch_utils.data.DataLoader(dataset: dataset, batch_size: batch_size, shuffle: null, collate_fn: collate_fn, num_workers: num_workers);

            var model_iterator = new PipelinePackIterator(dataloader, this.forward, loader_batch_size: batch_size, kwargs: forward_params);
            var final_iterator = new PipelineIterator(model_iterator, this.postprocess, kwargs: postprocess_params);

            return final_iterator;
        }

        public override dynamic run_single(dynamic inputs, Dictionary<string, dynamic> preprocess_params, Dictionary<string, dynamic> forward_params, Dictionary<string, dynamic> postprocess_params)
        {
            var all_outputs = new List<dynamic>();

            foreach(var model_inputs in this.preprocess(inputs, preprocess_parameters: preprocess_params))
            {
                var model_outputs = this.forward(model_inputs, forward_params);
                all_outputs.Add(model_outputs);
            }

            var outputs = this.postprocess(all_outputs, postprocess_params);

            return outputs;
        }
    }
}
