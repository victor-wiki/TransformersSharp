using TorchSharp;
using TransformersSharp.generation.streamers;

namespace TransformersSharp.generation.utils
{
    /// <summary>
    /// Decides when the decoding loop should stop, and hands each new token to a streamer.
    /// </summary>
    public class StopCheck
    {
        public BaseStreamer streamer { get; set; }

        public StopCheck(BaseStreamer streamer = null)
        {
            this.streamer = streamer;
        }

        public virtual bool call(torch.Tensor unfinished_sequences, torch.Tensor tokens, long length)
        {
            if(this.streamer is not null)
            {
                this.streamer.put(tokens.cpu());
            }

            return (bool)(unfinished_sequences.max() == 0);
        }

        /// <summary>
        /// Flush whatever is still held back, and report how many decoding steps have to be undone.
        /// </summary>
        /// <returns></returns>
        public virtual int finish()
        {
            return 0;
        }
    }
}
