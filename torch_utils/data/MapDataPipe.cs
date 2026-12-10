using TorchSharp;

namespace TransformersSharp.torch_utils.data
{
    public class MapDataPipe: Dataset<dynamic>
    {
        public override long Count => throw new NotImplementedException();

        public override dynamic GetItem(long index)
        {
            throw new NotImplementedException();
        }
    }
}
