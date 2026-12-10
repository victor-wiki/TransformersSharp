using System;
using System.Collections.Generic;
using System.Text;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace TransformersSharp.models.whisper
{
    public class WhisperForAudioClassification: WhisperPreTrainedModel
    {
        public WhisperEncoder encoder;
        public Parameter layer_weights;
        public Linear projector;
        public Linear classifier;

        public WhisperForAudioClassification(WhisperConfig config): base(config)
        {
            this.encoder = new WhisperEncoder(config);
            var num_layers = config.num_hidden_layers + 1;  // transformer layers + input embeddings

            if(config.use_weighted_layer_sum)
            {
                this.layer_weights = nn.Parameter(torch.ones(num_layers) / num_layers);
            }

            this.projector = nn.Linear(config.hidden_size, config.classifier_proj_size);
            this.classifier = nn.Linear(config.classifier_proj_size, config.num_labels.Value);

            // Initialize weights and apply final processing
            this.post_init();
        }

        public void freeze_encoder()
        {
            this.encoder._freeze_parameters();
        }
    }
}
