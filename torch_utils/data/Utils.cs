using System;
using System.Collections.Generic;
using System.Text;

namespace TransformersSharp.torch_utils.data
{
    public class Utils
    {
        internal static (int,int) _get_distributed_settings()
        {
            if(distributed.Utils.is_available())
            {
                return (0, 0); // (distributed.Utils.get_world_size(), distributed.Utils.get_rank()); ////to do
            }
            else
            {
                return (1, 0);
            }
        }
    }
}
