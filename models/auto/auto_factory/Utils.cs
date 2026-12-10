using System;
using System.Collections.Generic;
using System.Text;
using TransformersSharp.configuration_utils;
using TransformersSharp.Extension;

namespace TransformersSharp.models.auto.auto_factory
{
    public class Utils
    {
        internal static dynamic _get_model_class(PreTrainedConfig config, LazyAutoMapping model_mapping)
        {
            var supported_model = model_mapping.getitem(config.GetName() as string);

            return supported_model; ////to do: may be more than one
        }

        /// <summary>
        /// Adds `GenerationMixin` to the inheritance of `model_class`, if `model_class` is a PyTorch model.
        /// </summary>
        /// <param name="model_class"></param>
        public static dynamic add_generation_mixin_to_remote_model(dynamic model_class)
        {
            return model_class; ////to do
        }
    }
}
