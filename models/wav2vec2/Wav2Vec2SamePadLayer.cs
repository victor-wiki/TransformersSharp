using static TorchSharp.torch;

namespace TransformersSharp.models.wav2vec2
{
    public class Wav2Vec2SamePadLayer : nn.Module
    {
        public int num_pad_remove { get; set; }

        public Wav2Vec2SamePadLayer(int num_conv_pos_embeddings) : base(nameof(Wav2Vec2SamePadLayer))
        {
            this.num_pad_remove = num_conv_pos_embeddings % 2 == 0 ? 1 : 0;
        }

        public Tensor forward(Tensor hidden_states)
        {
            if (this.num_pad_remove > 0)
            {
                hidden_states = hidden_states[TensorIndex.Colon, TensorIndex.Colon, ..^this.num_pad_remove]; ////to do
            }

            return hidden_states;
        }
    }
}
