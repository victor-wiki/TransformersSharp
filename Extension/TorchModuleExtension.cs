using static TorchSharp.torch;

namespace TransformersSharp.Extension
{
    public static class TorchModuleExtension
    {
        public static void reset_parameters(this nn.Module module, bool updateModel = false)
        {
            module.ResetParameters(updateModel);
        }

        public static void reset_buffers(this nn.Module module)
        {
            module.ResetBuffers();
        }
    }
}
