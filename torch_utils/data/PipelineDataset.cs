using System.Diagnostics;
using TorchSharp.Modules;

namespace TransformersSharp.torch_utils.data
{
    public class PipelineDataset : Dataset<dynamic>
    {
        public dynamic dataset { get; set; }
        public Delegate process { get; set; }
        public Dictionary<string, dynamic> kwargs { get; set; }

        public override long Count => throw new NotImplementedException();

        public PipelineDataset(dynamic dataset, Delegate process, Dictionary<string,dynamic> kwargs)
        {
            this.dataset = dataset;
            this.process = process;
            this.kwargs = kwargs;
        }

        public override dynamic GetItem(long index)
        {
            var item = this.dataset[(int)index];

            var processed = this.process.DynamicInvoke(item, this.kwargs); ////to do

            return processed;
        }
    }
}
