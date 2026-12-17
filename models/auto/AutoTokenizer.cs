using SharpUtility.Extension;
using SharpUtility.Helper;
using TransformersSharp.configuration_utils;
using TransformersSharp.Extension;
using TransformersSharp.models.encoder_decoder;
using TransformersSharp.tokenization_utils;
using TransformersSharp.utils;

namespace TransformersSharp.models.auto
{
    /// <summary>
    /// This is a generic tokenizer class that will be instantiated as one of the tokenizer classes of the library when
    /// created with the [`AutoTokenizer.from_pretrained`] class method.
    /// </summary>
    public class AutoTokenizer
    {
        public static async Task<PreTrainedTokenizerBase> from_pretrained(string pretrained_model_name_or_path, List<dynamic> inputs = null, Dictionary<string, dynamic> kwargs = null)
        {
            kwargs ??= new Dictionary<string, dynamic>();

            PreTrainedConfig config = kwargs.pop("config", null);
            kwargs["_from_auto"] = true;

            // V5: Always use fast tokenizers, ignore use_fast parameter
            var _ = kwargs.pop("use_fast", null);
            string tokenizer_type = kwargs.pop("tokenizer_type", null);
            var trust_remote_code = kwargs.pop("trust_remote_code", null);
            var gguf_file = kwargs.GetValueOrDefault("gguf_file", null);
            var mistral_format = kwargs.pop("mistral_format", null);

            if (mistral_format == true)
            {
                tokenization_auto.use_mistral_format(pretrained_model_name_or_path, mistral_format: true, kwargs.clone());

                var tokenizer_class = tokenization_auto.tokenizer_class_from_name("MistralCommonBackend");

                return await get_toknizer(tokenizer_class, kwargs).from_pretrained(pretrained_model_name_or_path, kwargs: kwargs.clone());
            }

            // First, let's see whether the tokenizer_type is passed so that we can leverage it
            if (tokenizer_type is not null)
            {
                var tokenizer_class_name = tokenization_auto.TOKENIZER_MAPPING_NAMES.GetValueOrDefault(tokenizer_type, null);

                if (tokenizer_class_name is null)
                {
                    throw new Exception($"Passed `tokenizer_type` {tokenizer_type} does not exist. `tokenizer_type` should be one of: {string.Join(", ", tokenization_auto.TOKENIZER_MAPPING_NAMES.Keys)}.");
                }

                var tokenizer_class = tokenization_auto.tokenizer_class_from_name(tokenizer_class_name);

                if (tokenizer_class is null)
                {
                    throw new Exception($"Tokenizer class {tokenizer_class_name} is not currently imported.");
                }

                return await get_toknizer(tokenizer_class, kwargs).from_pretrained(pretrained_model_name_or_path, kwargs: kwargs.clone());
            }

            if (gguf_file is not null)
            {
                // Same split as `PreTrainedConfig.from_pretrained`: fast reader where covered, else legacy.

                ////to do
            }
            else if (config is null)
            {
                try
                {
                    kwargs.Add("trust_remote_code", trust_remote_code);

                    var result = await AutoConfig.from_pretrained(pretrained_model_name_or_path, kwargs.clone());

                    config = result.Item1;
                }
                catch (Exception ex)
                {
                    var result = await (new PreTrainedConfig(kwargs.clone())).from_pretrained(pretrained_model_name_or_path, kwargs: kwargs.clone());

                    config = result.Item1;
                }
            }

            string config_model_type = config.model_type;       
            var config_model_name = config.hasattr("model_name") ? config.getattr<string>("model_name") : null;

            // Next, let's try to use the tokenizer_config file to get the tokenizer class.
            Dictionary<string, dynamic> tokenizer_config = await tokenization_auto.get_tokenizer_config(pretrained_model_name_or_path, kwargs: kwargs.clone());
            string tokenizer_config_class = tokenizer_config.GetValueOrDefault("tokenizer_class", null);

            // Check for auto_map early to handle dynamic tokenizers properly
            dynamic tokenizer_auto_map = null;

            if (tokenizer_config.ContainsKey("auto_map"))
            {
                if (ObjectHelper.IsListOrTuple(tokenizer_config["auto_map"]))
                {
                    // Legacy format for dynamic tokenizers
                    tokenizer_auto_map = tokenizer_config["auto_map"];
                }
                else
                {
                    tokenizer_auto_map = tokenizer_config["auto_map"].GetValueOrDefault("AutoTokenizer", null);
                }
            }

            // Some specific checkpoints need TokenizersBackend because their config on the Hub really needs to be updated.
            var _name_or_path = config.getattr<string>("name_or_path", null);
            string _config_name_or_path = (_name_or_path is string) ? (_name_or_path as string).ToLower() : "";

            if (tokenizer_auto_map is null && tokenization_auto.MODEL_IDS_TO_TOKENIZERS_BACKEND.Any(item => StringHelper.FnmatchCase(_config_name_or_path, item)))
            {
                return await (new TokenizersBackend(kwargs:kwargs.clone())).from_pretrained(pretrained_model_name_or_path, kwargs: kwargs.clone());
            }

            // if there is a config, we can check that the tokenizer class != than model class.
            // Use the config class if it's a specialized tokenizer, otherwise fall back to TokenizersBackend.
            // Hub class should prioritize tokenizer_config.json or fallback to config.tokenizer_class.
            string _hub_class = tokenizer_config_class ?? config.getattr<string>("tokenizer_class", null);

            if (tokenizer_auto_map is null && _hub_class is not null && config_model_type is not null
            && config_model_type != "" && tokenization_auto.TOKENIZER_MAPPING_NAMES.GetValueOrDefault(config_model_type) is not null
            && ((tokenization_auto.TOKENIZER_MAPPING_NAMES.GetValueOrDefault(config_model_type) as string??"").RemoveSuffix("Fast")) != (_hub_class.RemoveSuffix("Fast")))
            {
                var registered_class_name = (tokenization_auto.TOKENIZER_MAPPING_NAMES.GetValueOrDefault(config_model_type) as string??"").RemoveSuffix("Fast");

                if (!(ArrayHelper.GetArray("TokenizersBackend", "PythonBackend", "PreTrainedTokenizerFast", "MistralCommonBackend").Contains(registered_class_name as string)))
                {
                    // If the hub class is known incorrect for this model type, use the registered class; otherwise trust the hub.
                    var class_name = tokenization_auto.MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS.Contains(config_model_type) || tokenization_auto.MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS.Contains(config_model_name) ?
                        registered_class_name : _hub_class;

                    Type tokenizer_class = tokenization_auto.tokenizer_class_from_name(class_name);

                    if (tokenizer_class is not null && !(ArrayHelper.GetArray("TokenizersBackend", "PythonBackend", "PreTrainedTokenizerFast").Contains(tokenizer_class.Name)))
                    {
                        return await get_toknizer(tokenizer_class, kwargs).from_pretrained(pretrained_model_name_or_path, init_inputs: inputs, kwargs: kwargs.clone());
                    }
                }

                if (registered_class_name == "MistralCommonBackend" && !kwargs.ContainsKey("fix_mistral_regex")
                    && tokenization_auto.use_mistral_format(pretrained_model_name_or_path, mistral_format: mistral_format, kwargs: kwargs.clone()))
                {
                    var tokenizer_class = tokenization_auto.tokenizer_class_from_name("MistralCommonBackend");

                    if (tokenizer_class is not null)
                    {
                        return await get_toknizer(tokenizer_class).from_pretrained(pretrained_model_name_or_path, init_inputs: inputs, kwargs: kwargs.clone());
                    }
                }

                return await (new TokenizersBackend(kwargs:kwargs.clone())).from_pretrained(pretrained_model_name_or_path, init_inputs: inputs, kwargs: kwargs.clone());

                //throw new Exception($"Tokenizer class '{_hub_class}' specified in the tokenizer config was not found. The tokenizer may need to be converted or re-saved.");
            }

            if (tokenizer_config.ContainsKey("_commit_hash"))
            {
                kwargs["_commit_hash"] = tokenizer_config["_commit_hash"];
            }

            if (tokenizer_config_class is not null && tokenizer_config_class.EndsWith("Fast"))
            {
                tokenizer_config_class = tokenizer_config_class.SkipLast(4).ToString();
            }

            var configTypeName = config.GetType().Name;

            var has_remote_code = tokenizer_auto_map is not null;
            var has_local_code = feature_extraction_auto.FEATURE_EXTRACTOR_MAPPING.contains(configTypeName)
                || tokenizer_config_class is not null
                && (tokenization_auto.tokenizer_class_from_name(tokenizer_config_class) is not null || tokenization_auto.tokenizer_class_from_name(tokenizer_config_class + "Fast") is not null);

            var explicit_local_code = has_local_code
                && !feature_extraction_auto.FEATURE_EXTRACTOR_MAPPING.contains(configTypeName)
                && (tokenizer_config_class is not null && !(
                tokenization_auto.tokenizer_class_from_name(tokenizer_config_class) ?? tokenization_auto.tokenizer_class_from_name(tokenizer_config_class + "Fast"))
                .GetType().FullName.StartsWith(Initor.ROOT_NAMESPACE)
                );

            // V5: Skip remote tokenizer for custom models with incorrect hub tokenizer class
            if (has_remote_code && tokenization_auto.MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS.Contains(config_model_type) && trust_remote_code != true)
            {
                has_remote_code = false;
                tokenizer_auto_map = null;
            }

            string class_ref = null;
            string upstream_repo = null;

            if (has_remote_code && !explicit_local_code)
            {
                // V5: Always prefer fast tokenizer (index 1), fallback to slow (index 0)
                if (tokenizer_auto_map[1] is not null)
                {
                    class_ref = tokenizer_auto_map[1];
                }
                else
                {
                    class_ref = tokenizer_auto_map[0];
                }

                if (class_ref.Contains("--"))
                {
                    upstream_repo = class_ref.Split("--")[0];
                }

                trust_remote_code = dynamic_module_utils.resolve_trust_remote_code(trust_remote_code, pretrained_model_name_or_path, has_local_code, has_remote_code, upstream_repo);
            }

            if (has_remote_code && trust_remote_code is not null && !explicit_local_code)
            {
                // BC v5: register *Fast aliases before remote code loads.
                if (tokenizer_config_class is not null)
                {
                    tokenization_auto.tokenizer_class_from_name(tokenizer_config_class.RemoveSuffix("Fast"));
                }

                Type tokenizer_class = await dynamic_module_utils.get_class_from_dynamic_module(class_ref, pretrained_model_name_or_path, kwargs: kwargs.clone());
                var __ = kwargs.pop("code_revision", null);

                var instance = get_toknizer(tokenizer_class, kwargs);

                return await instance.from_pretrained(pretrained_model_name_or_path, init_inputs: inputs, trust_remote_code : trust_remote_code, kwargs: kwargs.clone());
            }
            else if (tokenizer_config_class is not null)
            {
                var tokenizer_class_candidate = tokenizer_config_class;
                var tokenizer_class = tokenization_auto.tokenizer_class_from_name(tokenizer_class_candidate);

                if (tokenizer_class is null && !tokenizer_class_candidate.EndsWith("Fast"))
                {
                    tokenizer_class = tokenization_auto.tokenizer_class_from_name(tokenizer_class_candidate + "Fast");
                }

                if (tokenizer_class is not null && tokenizer_class.GetType().Name == "PythonBackend")
                {
                    tokenizer_class = typeof(TokenizersBackend);
                }

                // Fallback to TokenizersBackend if the class wasn't found
                if (tokenizer_class is null)
                {
                    tokenizer_class = typeof(TokenizersBackend);
                }

                return await get_toknizer(tokenizer_class, kwargs).from_pretrained(pretrained_model_name_or_path, init_inputs: inputs, kwargs: kwargs.clone());
            }
            else if (config.getattr<string>("tokenizer_class", null) is not null)
            {
                string _class = config.getattr<string>("tokenizer_class"); 

                if (!_class.Contains("PreTrainedTokenizerFast") && _class.EndsWith("Fast"))
                {
                    _class = _class.SkipLast(4).ToString();
                }

                var tokenizer_class = tokenization_auto.tokenizer_class_from_name(_class);

                return await get_toknizer(tokenizer_class, kwargs).from_pretrained(pretrained_model_name_or_path, init_inputs: inputs, kwargs: kwargs.clone());
            }

            // Otherwise we have to be creative.
            //if model is an encoder decoder, the encoder tokenizer class is used by default
            if(config is EncoderDecoderConfig edConfig)
            {
                if(edConfig.decoder.GetType()!= edConfig.encoder.GetType())
                {
                    LogHelper.LogWarnning($"The encoder model config class: {edConfig.encoder.GetType().Name} is different from the decoder model " +
                        $"config class: {edConfig.encoder.GetType().Name}. It is not recommended to use the " +
                        "`AutoTokenizer.from_pretrained()` method in this case. Please use the encoder and decoder " +
                         "specific tokenizer classes."); 
                }

                config = edConfig.encoder;
            }

            var model_type = configuration_auto.config_class_to_model_type(configTypeName) ?? config.getattr<string>("model_type", null);

            if(model_type is not null)
            {
                Type tokenizer_class = tokenization_auto.TOKENIZER_MAPPING.getitem(configTypeName) ?? typeof(TokenizersBackend);

                if(tokenizer_class is not null)
                {
                    if(tokenizer_class.Name == "MistralCommonBackend" &&
                        (kwargs.ContainsKey("fix_mistral_regex") || !tokenization_auto.use_mistral_format(pretrained_model_name_or_path, mistral_format : mistral_format, kwargs: kwargs.clone())
                         ))
                    {
                        tokenizer_class = typeof(TokenizersBackend);
                    }

                    if(tokenizer_class.IsSubclassOf(typeof(PreTrainedTokenizer)))
                    {
                        kwargs["cls"] = tokenizer_class;

                        return await new PreTrainedTokenizer(kwargs).from_pretrained(pretrained_model_name_or_path: pretrained_model_name_or_path, init_inputs: inputs, kwargs: kwargs);
                    }                   
                }
            }

            // Fallback: try tokenizer_class from tokenizer_config.json
            tokenizer_config_class = tokenizer_config.GetValueOrDefault("tokenizer_class", null);

            if(tokenizer_config_class is not null)
            {
                if(tokenizer_config_class != "TokenizersBackend" && tokenizer_config_class.EndsWith("Fast"))
                {
                    tokenizer_config_class = tokenizer_config_class.SkipLast(4).ToString();
                }

                var tokenizer_class = tokenization_auto.tokenizer_class_from_name(tokenizer_config_class);

                if(tokenizer_class is null && !tokenizer_config_class.EndsWith("Fast"))
                {
                    tokenizer_class = tokenization_auto.tokenizer_class_from_name(tokenizer_config_class + "Fast");
                }

                if(tokenizer_class is not null && tokenizer_class.GetName() == "PythonBackend")
                {
                    tokenizer_class = typeof(TokenizersBackend); 
                }

                if(tokenizer_class is null)
                {
                    tokenizer_class = typeof(TokenizersBackend);
                }

                return await get_toknizer(tokenizer_class, kwargs).from_pretrained(pretrained_model_name_or_path,  init_inputs: inputs, kwargs: kwargs.clone());
            }

            throw new Exception($"Unrecognized configuration class {configTypeName} to build an AutoTokenizer.\n" +
                $"Model type should be one of {string.Join(", ", tokenization_auto.TOKENIZER_MAPPING.keys)}.");
        }

        private static PreTrainedTokenizerBase get_toknizer(Type type, Dictionary<string,dynamic> kwargs = null)
        {
            bool useDefaultConstructor = !type.IsSubclassOf(typeof(TokenizersBackend));

            return PreTrainedTokenizerBase.get_toknizer(type, kwargs, useDefaultConstructor);
        }
    }
}
