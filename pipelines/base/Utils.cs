using NumSharp;
using NumSharp.Utilities;
using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;
using System;
using System.Collections.Generic;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using TorchSharp;
using TransformersSharp.configuration_utils;
using TransformersSharp.Extension;
using TransformersSharp.modeling_utils;
using TransformersSharp.models.auto;
using TransformersSharp.tokenization_utils;
using ValueError = PyException.common.ValueError;
using TypeError = PyException.common.TypeError;
using RuntimeError = PyException.common.RuntimeError;
using OSError = PyException.common.OSError;

namespace TransformersSharp.pipelines.@base
{
    public class Utils
    {
        public static (string, string) get_default_model_and_revision(Dictionary<string, dynamic> targeted_task, Dictionary<string, string> task_options)
        {
            var defaults = targeted_task["default"] as Dictionary<string, dynamic>;

            (string, string)? default_models = null;

            if (task_options.HasValue())
            {
                //if(!defaults.Contains(task_options)) ////to do
                //{
                //    throw new ValueError("The task does not provide any default models for options {task_options}");
                //}

                //var default_models = defaults[task_options]["model"];
            }
            else if (defaults.ContainsKey(""))
            {
                default_models = targeted_task["default"]["model"];
            }
            else
            {
                throw new ValueError("The task defaults can't be correctly selected.");
            }

            return default_models.Value;
        }

        public static async Task<PreTrainedModel> load_model(dynamic model, PreTrainedConfig config, List<Type> model_classes = null, string task = null, Dictionary<string, dynamic> model_kwargs = null)
        {
            model_kwargs ??= new Dictionary<string, dynamic>();

            if (model is string str)
            {
                model_kwargs["_from_pipeline"] = task;
                var class_tuple = model_classes is not null ? model_classes : new List<Type>();

                if (config.architectures is not null && config.architectures.Count > 0)
                {
                    var types = Assembly.GetExecutingAssembly().GetTypes();
                    var classes = new List<Type>();

                    foreach (var architecture in config.architectures)
                    {
                        var type = types.FirstOrDefault(item => item.Name == architecture);

                        if (type != null)
                        {
                            classes.Add(type);
                        }
                    }

                    class_tuple = EnumerableHelper.Concat(class_tuple, classes);
                }

                if (class_tuple.Count == 0)
                {
                    throw new ValueError($"Pipeline cannot infer suitable model classes from {model}");
                }

                var all_traceback = new Dictionary<string, dynamic>();

                Func<Type, Dictionary<string, dynamic>, Task<dynamic>> from_pretrained = async (type, args) =>
                {
                    string methodName = "from_pretrained";
                    var bindingFlags = BindingFlags.Public | BindingFlags.Static | BindingFlags.Instance;

                    MethodInfo method = type.GetMethod(methodName, bindingFlags);

                    if (method == null && type.BaseType != null)
                    {
                        method = type.BaseType.GetMethod(methodName, bindingFlags);
                    }

                    if (method == null)
                    {
                        throw new Exception($"Method {methodName} is not found!");
                    }

                    var instance = Activator.CreateInstance(type);

                    object result = method.Invoke(instance, new object[] { str, null, args.clone() });

                    dynamic res = await (Task<dynamic>)result;

                    return ObjectHelper.IsTuple(res) ? res.Item1 : res;
                };

                foreach (var model_class in class_tuple)
                {
                    var kwargs = model_kwargs.clone();

                    kwargs["cls"] = model_class;

                    try
                    {
                        model = await from_pretrained(model_class, kwargs);

                        // Stop loading on the first successful load.
                        break;
                    }
                    catch (Exception ex) when (ex is OSError or ValueError or TypeError or RuntimeError)
                    {
                        // `from_pretrained` may raise a `TypeError` or `RuntimeError` when the requested `dtype`
                        // is not supported on the execution device (e.g. bf16 on a consumer GPU). We capture those so
                        // we can transparently retry the load in float32 before surfacing an error to the user.
                        var fallback_tried = false;

                        if (kwargs.ContainsKey("dtype"))
                        {
                            fallback_tried = true;
                            var fp32_kwargs = kwargs.clone();
                            fp32_kwargs["dtype"] = torch.float32;

                            try
                            {
                                model = await from_pretrained(model, fp32_kwargs.clone());

                                LogHelper.LogWarnning("Falling back to torch.float32 because loading with the original dtype failed on the" +
                                    " target device.");
                                break;
                            }
                            catch (Exception e)
                            {
                                // If it still fails, capture the traceback and continue to the next class.
                                all_traceback[model_class.Name] = e.ToString();

                                continue;
                            }
                        }

                        // If no fallback was attempted or it also failed, record the original traceback.
                        if (!fallback_tried)
                        {
                            all_traceback[model_class.Name] = ex.ToString();
                        }

                        continue;
                    }
                }

                if (model is string)
                {
                    var error = "";

                    foreach (var (class_name, trace) in all_traceback)
                    {
                        error += $"while loading with {class_name}, an error is thrown:\n{trace}\n";
                    }

                    throw new ValueError($"Could not load model {model} with any of the following classes: {class_tuple}. See the original errors:\n\n{error}\n");
                }
            }

            return model;
        }

        public static dynamic no_collate_fn(List<dynamic> items)
        {
            if (items.Count != 1)
            {
                throw new ValueError("This collate_fn is meant to be used with batch_size=1");
            }

            return items[0];
        }

        public static Delegate pad_collate_fn(PreTrainedTokenizerBase tokenizer, object feature_extractor)
        {
            // Tokenizer
            dynamic t_padding_side = null;

            // Feature extractor
            string f_padding_side = null;
            int? f_padding_value = null;
            int? t_padding_value = null;

            if (tokenizer is null && feature_extractor is null)
            {
                throw new ValueError("Pipeline without tokenizer or feature_extractor cannot do batching");
            }

            if (tokenizer is not null)
            {
                if (tokenizer.pad_token_id is null)
                {
                    throw new ValueError("Pipeline with tokenizer without pad_token cannot do batching. You can try to set it with " +
                        "`pipe.tokenizer.pad_token_id = model.config.eos_token_id`.");
                }
                else
                {
                    t_padding_value = tokenizer.pad_token_id;
                    t_padding_side = tokenizer.padding_side;
                }
            }

            if (feature_extractor is not null)
            {
                // Feature extractor can be images, where no padding is expected
                f_padding_value = feature_extractor.getattr<dynamic>("padding_value", null);
                f_padding_side = feature_extractor.getattr<string>("padding_side", null);
            }

            if (t_padding_side is not null && f_padding_side is not null && t_padding_side != f_padding_side)
            {
                throw new ValueError($"The feature extractor, and tokenizer don't agree on padding side {t_padding_side} != {f_padding_side}");
            }

            var padding_side = "right";

            if (t_padding_side is not null)
            {
                padding_side = t_padding_side;
            }

            if (f_padding_side is not null)
            {
                padding_side = f_padding_side;
            }

            Func<List<dynamic>, dynamic> inner = (items) =>
            {
                HashSet<string> keys = items[0].Keys.ToHashSet();

                foreach (var item in items)
                {
                    HashSet<string> hs = item.Keys.ToHashSet();

                    if (!keys.SequenceEqual(hs))
                    {
                        throw new ValueError($"The elements of the batch contain different keys. Cannot batch them ({hs.ToFridenlyString()} !=" +
                            $" {keys.ToFridenlyString()})");
                    }
                }

                // input_values, input_pixels, input_ids, ...
                var padded = new Dictionary<string, dynamic>();

                foreach (var key in keys)
                {
                    int? _padding_value = null;

                    if (key == "input_ids")
                    {
                        // ImageGPT uses a feature extractor
                        if (tokenizer is null && feature_extractor is not null)
                        {
                            _padding_value = f_padding_value;
                        }
                        else
                        {
                            _padding_value = t_padding_value;
                        }
                    }
                    else if (ArrayHelper.GetArray("input_values", "pixel_values", "input_features").Contains(key))
                    {
                        _padding_value = f_padding_value;
                    }
                    else if (ArrayHelper.GetArray("p_mask", "special_tokens_mask").Contains(key))
                    {
                        _padding_value = 1;
                    }
                    else if (ArrayHelper.GetArray("attention_mask", "token_type_ids").Contains(key))
                    {
                        _padding_value = 0;
                    }
                    else
                    {
                        // This is likely another random key maybe even user provided
                        _padding_value = 0;
                    }

                    padded[key] = _pad(items, key, _padding_value, padding_side);
                }

                return padded;
            };

            return inner;
        }

        private static dynamic _pad(List<dynamic> items, string key, int? padding_value, string padding_side)
        {
            var batch_size = items.Count;

            if (items[0][key] is torch.Tensor tensor)
            {
                // Others include `attention_mask` etc...
                var shape = tensor.shape;
                var dim = tensor.ndim;

                if (dim == 1)
                {
                    // We have a list of 1-dim torch tensors, which can be stacked without padding
                    return torch.cat(items.Select(item => item[key] as torch.Tensor).ToArray(), dim: 0);
                }

                if (ArrayHelper.GetArray("pixel_values", "image").Contains(key))
                {
                    // This is probable image so padding shouldn't be necessary
                    // B, C, H, W
                    return torch.cat(items.Select(item => item[key] as torch.Tensor).ToArray(), dim: 0);
                }
                else if (dim == 4 && key == "input_features")
                {
                    return torch.cat(items.Select(item => item[key] as torch.Tensor).ToArray(), dim: 0);
                }

                var max_length = items.Select(item => (long)item[key].shape[1]).Max();
                var min_length = items.Select(item => (long)item[key].shape[1]).Min();
                var dtype = items[0][key].dtype;

                if (dim == 2 && max_length == min_length)
                {
                    // Bypass for `ImageGPT` which doesn't provide a padding value, yet
                    // we can consistently pad since the size should be matching
                    return torch.cat(items.Select(item => item[key] as torch.Tensor).ToArray(), dim: 0);
                }
                else
                {
                    tensor = torch.full(EnumerableHelper.Concat([batch_size, max_length], shape.Skip(2)).ToArray(), value: padding_value, dtype: dtype);
                }

                int i = 0;

                foreach(var item in items)
                {
                    if(padding_side == "left")
                    {
                        tensor[i, ^item[key][0].Count..] = item[key][0];
                    }
                    else
                    {
                        tensor[i, ..item[key][0].Count] = item[key][0];
                    }

                    i++;
                }

                return tensor;
            }
            else
            {
                return items.Select(item => item[key]).ToList();
            }
        }
    }
}
