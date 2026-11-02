using static TorchSharp.torch;

namespace TransformersSharp.quantizers
{
    public class quantizers_utils
    {
        public static (nn.Module, string) get_module_from_name(dynamic module, string tensor_name)
        {
            if(tensor_name.Contains("."))
            {
                int index = tensor_name.LastIndexOf(".");

                var module_name = tensor_name.Substring(0, index);
                tensor_name = tensor_name.Substring(index + 1);

                module = module.get_submodule(module_name);
            }

            return (module, tensor_name);
        }
    }
}
