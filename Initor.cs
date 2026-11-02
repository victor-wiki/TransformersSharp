using System.Text.RegularExpressions;
using TorchSharp;

namespace TransformersSharp
{
    public class Initor
    {
        public static string VERSION = "5.17.0";
        public static string PYTHON_VERSION = "3.14.6";    
        public static readonly string ROOT_NAMESPACE= nameof(TransformersSharp);

        public static string GetNamedKeyName(string key)
        {
            if(string.IsNullOrEmpty(key))
            {
                return key;
            }

            return Regex.Replace(key, torch.nn.Module.KeyItemReplacePattern, "");
        }
    }
}
