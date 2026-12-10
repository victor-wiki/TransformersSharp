namespace TransformersSharp.generation.streamers
{
    /// <summary>
    /// Base class from which `.generate()` streamers should inherit.
    /// </summary>
    public abstract class BaseStreamer
    {
        public abstract void put(dynamic value);

        public abstract void end();
    }
}
