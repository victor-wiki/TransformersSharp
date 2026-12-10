using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;
using System;
using System.Collections.Generic;
using System.Text;
using TorchSharp;
using TransformersSharp.Extension;

namespace TransformersSharp.generation.logits_process
{
    public class LogitsProcessorList : List<LogitsProcessor>
    {
        public LogitsProcessorList() { }

        public torch.Tensor call(torch.Tensor input_ids, torch.Tensor scores, Dictionary<string, dynamic> kwargs = null)
        {
            foreach (var processor in this)
            {
                var method = MethodHelper.GetMethod(processor.GetType(), "call");
                var function_args = method.GetParameters();
                var names = function_args.Select(item => item.Name).ToArray();

                if (function_args.Length > 2)
                {
                    if (!kwargs.All(arg => names.Skip(2).Contains(arg.Key)))
                    {
                        throw new ValueError($"Make sure that all the required parameters: {names.ToFridenlyString()} for " +
                            $"{processor.GetName()} are passed to the logits processor.");
                    }

                    scores = processor.call(input_ids, scores, kwargs: kwargs);
                }
                else
                {
                    scores = processor.call(input_ids, scores);
                }
            }

            return scores;
        }
    }
}
