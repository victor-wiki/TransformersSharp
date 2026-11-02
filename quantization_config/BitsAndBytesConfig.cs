namespace TransformersSharp.quantization_config
{
    /// <summary>
    /// This is a wrapper class about all possible attributes and features that you can play with a model that has been
    /// loaded using `bitsandbytes`.
    /// 
    /// Currently only supports `LLM.int8()`, `FP4`, and `NF4` quantization. If more methods are added to `bitsandbytes`,
    /// then more arguments will be added to this class.
    /// </summary>
    public class BitsAndBytesConfig: QuantizationConfigMixin
    {

    }
}
