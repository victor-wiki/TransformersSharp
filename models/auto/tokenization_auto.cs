using SharpUtility.Helper;
using TransformersSharp.tokenization_utils;
using TransformersSharp.utils;

namespace TransformersSharp.models.auto
{
    public class tokenization_auto
    {
        private static LazyAutoMapping _TOKENIZER_MAPPING;

        private static bool is_tokenizers_available => import_utils.is_tokenizers_available();
        private static bool is_sentencepiece_available => import_utils.is_sentencepiece_available();
        private static bool is_g2p_en_available => import_utils.is_g2p_en_available();
        private static bool is_mistral_common_available => import_utils.is_mistral_common_available();

        public static LazyAutoMapping TOKENIZER_MAPPING => _TOKENIZER_MAPPING;

        static tokenization_auto()
        {
            _TOKENIZER_MAPPING = new LazyAutoMapping(auto_mappings.CONFIG_MAPPING_NAMES, TOKENIZER_MAPPING_NAMES);
        }

        public static readonly OrderedDictionary<string, dynamic> TOKENIZER_MAPPING_NAMES = new OrderedDictionary<string, dynamic>()
        {
            {"EvollaModel", is_tokenizers_available? "TokenizersBackend": null},
            {"aimv2",  is_tokenizers_available? "CLIPTokenizer": null},
            {"albert",  is_tokenizers_available? "AlbertTokenizer": null},
            {"align",  is_tokenizers_available? "BertTokenizer": null},
            {"aria",  is_tokenizers_available?"TokenizersBackend" : null},
            {"audioflamingo3",  is_tokenizers_available?"Qwen2Tokenizer" : null},
            {"aya_vision",  is_tokenizers_available? "CohereTokenizer": null},
            {"bark", is_tokenizers_available? "BertTokenizer" : null},
            {"bart",  is_tokenizers_available? "RobertaTokenizer": null},
            {"barthez",  is_tokenizers_available? "BarthezTokenizer": null},
            {"bartpho", "BartphoTokenizer"},
            {"bert",  is_tokenizers_available? "BertTokenizer": null},
            {"bert-generation",  is_sentencepiece_available?"BertGenerationTokenizer": null},
            {"bert-japanese", "BertJapaneseTokenizer"},
            {"bertweet", "BertweetTokenizer"},
            {"big_bird",  is_tokenizers_available? "BigBirdTokenizer": null},
            {"bigbird_pegasus",  is_tokenizers_available? "TokenizersBackend": null},
            {"biogpt", "BioGptTokenizer"},
            {"blenderbot",  is_tokenizers_available? "BlenderbotTokenizer": null},
            {"blenderbot-small", "BlenderbotSmallTokenizer"},
            {"blip",  is_tokenizers_available? "BertTokenizer": null},
            {"blip-2",  is_tokenizers_available? "GPT2Tokenizer": null},
            {"bridgetower", "RobertaTokenizer"},
            {"bros",  is_tokenizers_available? "BertTokenizer": null},
            {"byt5", "ByT5Tokenizer"},
            {"camembert",  is_tokenizers_available? "CamembertTokenizer": null},
            {"canary", is_tokenizers_available? "TokenizersBackend" : null},
            {"canine", "CanineTokenizer"},
            {"chinese_clip",  is_tokenizers_available? "BertTokenizer": null},
            {"clap", "RobertaTokenizer"},
            {"clip", is_tokenizers_available?  "CLIPTokenizer": null},
            {"clipseg", is_tokenizers_available?"CLIPTokenizer"  : null},
            {"clvp", "ClvpTokenizer"},
            {"code_llama",  is_tokenizers_available?"CodeLlamaTokenizer" : null},
            {"codegen", is_tokenizers_available?  "GPT2Tokenizer": null},
            {"cohere",  is_tokenizers_available? "CohereTokenizer": null},
            {"cohere2", is_tokenizers_available? "CohereTokenizer" : null},
            {"colqwen2",  is_tokenizers_available?"Qwen2Tokenizer" : null},
            {"convbert",  is_tokenizers_available? "BertTokenizer": null},
            {"cosmos3_omni", is_tokenizers_available?"Qwen2Tokenizer"  : null},
            {"cpm", is_tokenizers_available? "CpmTokenizer" : null},
            {"cpmant", "CpmAntTokenizer"},
            {"ctrl", "CTRLTokenizer"},
            {"data2vec-audio", "Wav2Vec2CTCTokenizer"},
            {"data2vec-text", "RobertaTokenizer"},
            {"dbrx", is_tokenizers_available?"GPT2Tokenizer"  : null},
            {"deberta", is_tokenizers_available?"DebertaTokenizer"  : null},
            {"deberta-v2",  is_tokenizers_available? "DebertaV2Tokenizer": null},
            {"dia", "DiaTokenizer"},
            {"diffusion_gemma",  is_tokenizers_available? "GemmaTokenizer": null},
            {"distilbert", is_tokenizers_available? "BertTokenizer" : null},
            {"dpr",  is_tokenizers_available?"DPRQuestionEncoderTokenizer" : null},
            {"electra", is_tokenizers_available?"BertTokenizer"  : null},
            {"emu3", is_tokenizers_available? "GPT2Tokenizer" : null},
            {"ernie", is_tokenizers_available?"BertTokenizer"  : null},
            {"esm", "EsmTokenizer"},
            {"esmc", is_tokenizers_available? "EsmcTokenizer" : null},
            {"esmfold2",is_tokenizers_available? "EsmcTokenizer"  : null},
            {"falcon_mamba",  is_tokenizers_available? "GPTNeoXTokenizer": null},
            {"fastspeech2_conformer", is_g2p_en_available?"FastSpeech2ConformerTokenizer"  : null},
            {"flaubert", "FlaubertTokenizer"},
            {"flava",  is_tokenizers_available? "BertTokenizer": null},
            {"flex_olmo",is_tokenizers_available? "TokenizersBackend"  : null},
            {"florence2", is_tokenizers_available? "BartTokenizer" : null},
            {"fnet",is_tokenizers_available?  "FNetTokenizer" : null},
            {"fsmt", "FSMTTokenizer"},
            {"fun_asr_nano",  is_tokenizers_available? "Qwen2Tokenizer": null},
            {"funnel",  is_tokenizers_available?"FunnelTokenizer" : null},
            {"gemma",  is_tokenizers_available? "GemmaTokenizer": null},
            {"gemma2",  is_tokenizers_available?"GemmaTokenizer" : null},
            {"gemma3",is_tokenizers_available? "GemmaTokenizer"  : null},
            {"gemma3_text", is_tokenizers_available? "GemmaTokenizer" : null},
            {"gemma3n",is_tokenizers_available?  "GemmaTokenizer" : null},
            {"gemma3n_text",is_tokenizers_available? "GemmaTokenizer"  : null},
            {"git",  is_tokenizers_available?"BertTokenizer" : null},
            {"glm", is_tokenizers_available?"TokenizersBackend"  : null},
            {"glm4", is_tokenizers_available? "TokenizersBackend" : null},
            {"glm4_moe",  is_tokenizers_available? "TokenizersBackend": null},
            {"glm4_moe_lite", is_tokenizers_available? "TokenizersBackend" : null},
            {"glm4v", is_tokenizers_available? "TokenizersBackend" : null},
            {"glm4v_moe",is_tokenizers_available?  "TokenizersBackend" : null},
            {"glm_image", is_tokenizers_available?"TokenizersBackend"  : null},
            {"glmasr", is_tokenizers_available? "TokenizersBackend" : null},
            {"got_ocr2",  is_tokenizers_available?"TokenizersBackend" : null},
            {"gpt-sw3", is_sentencepiece_available? "GPTSw3Tokenizer" :null},
            {"gpt2",is_tokenizers_available?  "GPT2Tokenizer" : null},
            {"gpt_bigcode", is_tokenizers_available?"TokenizersBackend"  : null},
            {"gpt_neo",  is_tokenizers_available? "GPT2Tokenizer": null},
            {"gpt_neox",  is_tokenizers_available? "GPTNeoXTokenizer": null},
            {"gpt_neox_japanese", "GPTNeoXJapaneseTokenizer"},
            {"gptj",is_tokenizers_available?  "GPT2Tokenizer" : null},
            {"granite", is_tokenizers_available? "TokenizersBackend" : null},
            {"granite_speech5_ctc", is_tokenizers_available?  "ParakeetTokenizer": null},
            {"granitemoe", is_tokenizers_available? "TokenizersBackend" : null},
            {"granitemoehybrid", is_tokenizers_available? "TokenizersBackend" : null},
            {"granitemoeshared",is_tokenizers_available? "TokenizersBackend"  : null},
            {"grounding-dino", is_tokenizers_available? "BertTokenizer" : null},
            {"groupvit",  is_tokenizers_available?"CLIPTokenizer" : null},
            {"herbert",  is_tokenizers_available? "HerbertTokenizer": null},
            {"hubert", "Wav2Vec2CTCTokenizer"},
            {"hunyuan_vl",is_tokenizers_available? "Qwen2Tokenizer"  : null},
            {"hyperclovax_vision_v2",  is_tokenizers_available?"GPT2Tokenizer" : null},
            {"ibert", "RobertaTokenizer"},
            {"idefics",  is_tokenizers_available?"LlamaTokenizer" : null},
            {"idefics2", is_tokenizers_available?"LlamaTokenizer"  : null},
            {"instructblip",  is_tokenizers_available? "GPT2Tokenizer": null},
            {"instructblipvideo", is_tokenizers_available? "GPT2Tokenizer" : null},
            {"internvl",  is_tokenizers_available?"Qwen2Tokenizer" : null},
            {"jais2", is_tokenizers_available? "GPT2Tokenizer" : null},
            {"jina_embeddings_v3", is_tokenizers_available? "XLMRobertaTokenizer" : null},
            {"kimi_k25",  is_tokenizers_available?"TokenizersBackend" : null},
            {"kimi_linear", is_tokenizers_available? "TokenizersBackend" : null},
            {"kosmos-2",  is_tokenizers_available?"TokenizersBackend" : null},
            {"lasr_ctc",is_tokenizers_available?  "LasrTokenizer" : null},
            {"lasr_encoder", is_tokenizers_available?"LasrTokenizer"  : null},
            {"layoutlm",is_tokenizers_available?  "BertTokenizer" : null},
            {"layoutlmv2",  is_tokenizers_available?"LayoutLMv2Tokenizer" : null},
            {"layoutlmv3", is_tokenizers_available? "LayoutLMv3Tokenizer" : null},
            {"layoutxlm", is_tokenizers_available?"LayoutXLMTokenizer"  : null},
            {"led",  is_tokenizers_available? "LEDTokenizer": null},
            {"lighton_ocr", is_tokenizers_available? "Qwen2TokenizerFast" : null},
            {"lilt",  is_tokenizers_available? "RobertaTokenizer": null},
            {"longformer",  is_tokenizers_available? "RobertaTokenizer": null},
            {"luke", "LukeTokenizer"},
            {"lxmert",  is_tokenizers_available? "LxmertTokenizer": null},
            {"m2m_100", is_sentencepiece_available? "M2M100Tokenizer": null},
            {"mamba",  is_tokenizers_available? "GPTNeoXTokenizer": null},
            {"mamba2",  is_tokenizers_available?"GPTNeoXTokenizer" : null},
            {"marian",  is_sentencepiece_available?"MarianTokenizer": null},
            {"markuplm",  is_tokenizers_available? "MarkupLMTokenizer": null},
            {"mbart",  is_tokenizers_available?"MBartTokenizer" : null},
            {"mbart50",  is_tokenizers_available?"MBart50Tokenizer" : null},
            {"mega", "RobertaTokenizer"},
            {"megatron-bert", is_tokenizers_available?"BertTokenizer"  : null},
            {"metaclip_2",  is_tokenizers_available?"XLMRobertaTokenizer" : null},
            {"mgp-str", "MgpstrTokenizer"},
            {"mimo_v2_flash",  is_tokenizers_available?"TokenizersBackend" : null},
            {"minicpmv4_6",  is_tokenizers_available? "TokenizersBackend": null},
            {
                "ministral", is_mistral_common_available? "MistralCommonBackend":(is_tokenizers_available? "TokenizersBackend" : null)
            },
            {
                "ministral3",is_mistral_common_available? "MistralCommonBackend":(is_tokenizers_available? "TokenizersBackend": null)
            },
            {
                "mistral",is_mistral_common_available? "MistralCommonBackend":(is_tokenizers_available?"TokenizersBackend" : null )
            },
            {
                "mistral3",is_mistral_common_available? "MistralCommonBackend":(is_tokenizers_available? "TokenizersBackend": null)
            },
            {
                "mixtral",is_mistral_common_available? "MistralCommonBackend":(is_tokenizers_available? "TokenizersBackend": null)
            },
            {"mluke", is_sentencepiece_available? "MLukeTokenizer" : null},
            {"mm-grounding-dino",  is_tokenizers_available?"BertTokenizer" : null},
            {"mobilebert",  is_tokenizers_available? "MobileBertTokenizer": null},
            {"mpnet", is_tokenizers_available?"MPNetTokenizer"  : null},
            {"mpt",  is_tokenizers_available?"GPTNeoXTokenizer" : null},
            {"mra", "RobertaTokenizer"},
            {"mt5", is_tokenizers_available? "T5Tokenizer" : null},
            {"musicgen", is_tokenizers_available? "T5Tokenizer" : null},
            {"musicgen_melody",  is_tokenizers_available?"T5Tokenizer" : null},
            {"mvp", is_tokenizers_available? "MvpTokenizer" : null},
            {"myt5", "MyT5Tokenizer"},
            {"nemotron3_5_asr",  is_tokenizers_available?"ParakeetTokenizer" : null},
            {"nemotron_asr_streaming", is_tokenizers_available?"ParakeetTokenizer"  : null},
            {"nezha", is_tokenizers_available?"BertTokenizer"  : null},
            {"nllb",  is_tokenizers_available?"NllbTokenizer" : null},
            {"nllb-moe",is_tokenizers_available? "NllbTokenizer"  : null},
            {"nomic_bert",  is_tokenizers_available? "BertTokenizer": null},
            {"nougat",  is_tokenizers_available? "NougatTokenizer": null},
            {"nystromformer", is_tokenizers_available?"TokenizersBackend"  : null},
            {"olmo",  is_tokenizers_available?"GPTNeoXTokenizer" : null},
            {"olmo2",  is_tokenizers_available?"TokenizersBackend" : null},
            {"olmo3", is_tokenizers_available? "TokenizersBackend" : null},
            {"olmo_hybrid", is_tokenizers_available? "TokenizersBackend" : null},
            {"olmoe", is_tokenizers_available? "GPTNeoXTokenizer" : null},
            {"omdet-turbo",  is_tokenizers_available?"CLIPTokenizer" : null},
            {"oneformer", is_tokenizers_available?"CLIPTokenizer"  : null},
            {"openai-gpt", is_tokenizers_available? "OpenAIGPTTokenizer" : null},
            {"opt", is_tokenizers_available?"GPT2Tokenizer"  : null},
            {"ovis2", is_tokenizers_available?"Qwen2Tokenizer"  : null},
            {"owlv2",  is_tokenizers_available? "CLIPTokenizer": null},
            {"owlvit", is_tokenizers_available? "CLIPTokenizer" : null},
            {"parakeet_ctc",  is_tokenizers_available?"ParakeetTokenizer" : null},
            {"parakeet_rnnt",  is_tokenizers_available?"ParakeetTokenizer" : null},
            {"parakeet_tdt",  is_tokenizers_available?"ParakeetTokenizer" : null},
            {"pegasus", is_tokenizers_available?"PegasusTokenizer"  : null},
            {"pegasus_x",is_tokenizers_available?  "TokenizersBackend" : null},
            {"perceiver", "PerceiverTokenizer"},
            {"persimmon", is_tokenizers_available?"TokenizersBackend"  : null},
            {"phi",  is_tokenizers_available? "GPT2Tokenizer": null},
            {"phobert", "PhobertTokenizer"},
            {"pix2struct", is_tokenizers_available?"TokenizersBackend"  : null},
            {
                "pixtral",is_mistral_common_available? "MistralCommonBackend":(is_tokenizers_available? "TokenizersBackend": null)
            },
            {"plbart",  is_tokenizers_available? "PLBartTokenizer": null},
            {"pp_formulanet", is_tokenizers_available? "NougatTokenizer" : null},
            {"prophetnet", "ProphetNetTokenizer"},
            {"qdqbert",  is_tokenizers_available?"BertTokenizer" : null},
            {"qianfan_ocr", is_tokenizers_available? "Qwen2Tokenizer" : null},
            {"qwen2",  is_tokenizers_available? "Qwen2Tokenizer": null},
            {"qwen2_5_omni",is_tokenizers_available? "Qwen2Tokenizer"  : null},
            {"qwen2_5_vl",  is_tokenizers_available?"Qwen2Tokenizer" : null},
            {"qwen2_audio", is_tokenizers_available? "Qwen2Tokenizer" : null},
            {"qwen2_moe", is_tokenizers_available?"Qwen2Tokenizer"  : null},
            {"qwen2_vl",is_tokenizers_available?  "Qwen2Tokenizer" : null},
            {"qwen3",  is_tokenizers_available?"Qwen2Tokenizer" : null},
            {"qwen3_5",  is_tokenizers_available? "Qwen3_5Tokenizer": null},
            {"qwen3_5_moe",  is_tokenizers_available?"Qwen3_5Tokenizer" : null},
            {"qwen3_5_text", is_tokenizers_available? "Qwen3_5Tokenizer" : null},
            {"qwen3_asr",  is_tokenizers_available?"Qwen2Tokenizer" : null},
            {"qwen3_moe", is_tokenizers_available? "Qwen2Tokenizer" : null},
            {"qwen3_next",is_tokenizers_available? "Qwen2Tokenizer"  : null},
            {"qwen3_omni_moe", is_tokenizers_available?"Qwen2Tokenizer"  : null},
            {"qwen3_vl",  is_tokenizers_available? "Qwen2Tokenizer": null},
            {"qwen3_vl_moe",  is_tokenizers_available?"Qwen2Tokenizer" : null},
            {"qwen4_exp",is_tokenizers_available? "Qwen3_5Tokenizer"  : null},
            {"rag", "RagTokenizer"},
            {"realm", is_tokenizers_available?"BertTokenizer"  : null},
            {"recurrent_gemma",  is_tokenizers_available? "GemmaTokenizer": null},
            {"reformer",  is_tokenizers_available?"ReformerTokenizer" : null},
            {"rembert",  is_tokenizers_available? "RemBertTokenizer": null},
            {"retribert",is_tokenizers_available? "BertTokenizer"  : null},
            {"roberta", "RobertaTokenizer"},
            {"roberta-prelayernorm", "RobertaTokenizer"},
            {"roc_bert", "RoCBertTokenizer"},
            {"roformer", is_tokenizers_available? "RoFormerTokenizer" : null},
            {"rwkv",  is_tokenizers_available?"GPTNeoXTokenizer" : null},
            {"sam3",  is_tokenizers_available?"CLIPTokenizer" : null},
            {"sam3_video", is_tokenizers_available?"CLIPTokenizer"  : null},
            {"seamless_m4t",  is_tokenizers_available?"SeamlessM4TTokenizer" : null},
            {"seamless_m4t_v2", is_tokenizers_available?"SeamlessM4TTokenizer"  : null},
            {"shieldgemma2", is_tokenizers_available? "GemmaTokenizer" : null},
            {"siglip", is_sentencepiece_available? "SiglipTokenizer": null},
            {"siglip2", is_tokenizers_available? "Siglip2Tokenizer" : null},
            {"speech_to_text", is_sentencepiece_available? "Speech2TextTokenizer" : null},
            {"speecht5", is_sentencepiece_available? "SpeechT5Tokenizer": null},
            {"splinter", "SplinterTokenizer"},
            {"squeezebert", is_tokenizers_available? "BertTokenizer" : null},
            {"stablelm", is_tokenizers_available? "TokenizersBackend" : null},
            {"starcoder2",  is_tokenizers_available?"GPT2Tokenizer" : null},
            {"switch_transformers",  is_tokenizers_available?"T5Tokenizer" : null},
            {"t5",is_tokenizers_available?  "T5Tokenizer" : null},
            {"t5gemma",  is_tokenizers_available?"GemmaTokenizer" : null},
            {"tapas", "TapasTokenizer"},
            {"tipsv2", is_sentencepiece_available? "Tipsv2Tokenizer": null},
            {"trocr", is_tokenizers_available?"XLMRobertaTokenizer"  : null},
            {"tvp",  is_tokenizers_available?"BertTokenizer" : null},
            {"udop",is_tokenizers_available? "UdopTokenizer"  : null},
            {"umt5",is_tokenizers_available? "TokenizersBackend"  : null},
            {"unispeech", "Wav2Vec2CTCTokenizer"},
            {"unispeech-sat", "Wav2Vec2CTCTokenizer"},
            {"vibevoice", is_tokenizers_available? "Qwen2TokenizerFast" : null},
            {"videoprism", is_tokenizers_available? "VideoPrismTokenizer" : null},
            {"vilt", is_tokenizers_available?"BertTokenizer"  : null},
            {"visual_bert",is_tokenizers_available? "BertTokenizer"  : null},
            {"vits", "VitsTokenizer"},
            {
                "voxtral",is_mistral_common_available? "MistralCommonBackend":(is_tokenizers_available? "TokenizersBackend": null)
            },
            {
                "voxtral_realtime",is_mistral_common_available?"MistralCommonBackend":(is_tokenizers_available? "TokenizersBackend" : null)
            },
            {"wav2vec2", "Wav2Vec2CTCTokenizer"},
            {"wav2vec2-bert", "Wav2Vec2CTCTokenizer"},
            {"wav2vec2-conformer", "Wav2Vec2CTCTokenizer"},
            {"wav2vec2_phoneme", "Wav2Vec2PhonemeCTCTokenizer"},
            {"whisper",  is_tokenizers_available? "WhisperTokenizer": null},
            {"xclip", is_tokenizers_available? "CLIPTokenizer" : null},
            {"xglm", is_tokenizers_available? "XGLMTokenizer" : null},
            {"xlm", "XLMTokenizer"},
            {"xlm-roberta", is_tokenizers_available? "XLMRobertaTokenizer" : null},
            {"xlm-roberta-xl", is_tokenizers_available? "TokenizersBackend" : null},
            {"xlnet",  is_tokenizers_available? "XLNetTokenizer": null},
            {"xlstm",  is_tokenizers_available? "GPTNeoXTokenizer": null},
            {"xmod",  is_tokenizers_available? "XLMRobertaTokenizer": null},
            {"yoso",  is_tokenizers_available? "AlbertTokenizer": null},
            {"zaya",  is_tokenizers_available? "GemmaTokenizer": null},
        };

        public static readonly List<string> MODEL_IDS_TO_TOKENIZERS_BACKEND = [
                                    "deepseek-ai/deepseek-r1-distill-llama-*",
                                    "deepseek-ai/deepseek-coder-*",
                                    "allenai/dolma2-tokenizer",
                                    "google/umt5-small",
                                    "naver-clova-ix/donut-*",
                                    "salesforce/blip2-opt-*",
                                    "salesforce/blip2-flan-t5-*",
                                    "salesforce/instructblip-flan-t5-*",
                                    "stepfun-ai/step-3.7-*",
                                ];


        /// <summary>
        /// Models with incorrect tokenizer_class in their Hub tokenizer_config.json files.
        /// These models will be forced to use TokenizersBackend.
        /// </summary>
        public static readonly HashSet<string> MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS = new HashSet<string>() {
            "arctic",
            "chameleon",
            "chatlm",
            "deepseek_v2",
            "deepseek_v3",
            "deepseek_v32",
            "deepseek_v4",
            "deepseek_vl",
            "deepseek_vl_hybrid",
            "deepseek_vl_v2",
            "deepseek_ocr",
            "deepseek_ocr2",
            "ernie4_5",
            "ernie4_5_moe",
            "fuyu",
            "h2ovl_chat",
            "hyperclovax",
            "hyperclovax_vlm",
            "hyperclovax_vision_v2",
            "internlm2",
            "jamba",
            "janus",
            "llava",
            "llava_next",
            "minicpm3",
            "minicpmv",
            "minimax_m2",
            "modernbert",
            "modernbert-decoder",
            "molmo",
            "molmo2",
            "nemotron",
            "nvfp4",
            "opencua",
            "openvla",
            "paddleocr_vl",
            "phi3",
            "phi3_v",
            "phimoe",
            "qwen2",
            "step3p5",
            "step3_vl",
            "vipllava",
            "cohere_asr",
            "camembertv2-base",
            "smolvlm"
        };


        /// <summary>
        /// Probe whether to use the MistralCommonBackend for *pretrained_model_name_or_path*.
        /// </summary>
        /// <param name="pretrained_model_name_or_path"></param>
        /// <param name="mistral_format"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public static bool use_mistral_format(string pretrained_model_name_or_path, bool? mistral_format = null, Dictionary<string, dynamic> kwargs = null)
        {
            return false;////to dl
        }

        public static Type tokenizer_class_from_name(string class_name)
        {
            foreach (var item in TOKENIZER_MAPPING_NAMES)
            {
                var module_name = item.Key;
                var tokenizer_class = item.Value;

                if (tokenizer_class == class_name)
                {
                    module_name = configuration_auto.model_type_to_module_name(module_name);

                    string fullName = $"{Initor.ROOT_NAMESPACE}.models.{module_name}.{tokenizer_class}";

                    return Type.GetType(fullName);
                }
            }

            return null;
        }

        /// <summary>
        /// Loads the tokenizer configuration from a pretrained model tokenizer configuration.
        /// </summary>
        /// <param name="pretrained_model_name_or_path"></param>
        /// <param name="cache_dir"></param>
        /// <param name="force_download"></param>
        /// <param name="proxies"></param>
        /// <param name="token"></param>
        /// <param name="revision"></param>
        /// <param name="local_files_only"></param>
        /// <param name="subfolder"></param>
        /// <param name="kwargs"></param>
        /// <returns></returns>
        public static async Task<Dictionary<string, dynamic>> get_tokenizer_config(string pretrained_model_name_or_path,
                                                                        string cache_dir = null,
                                                                        bool force_download = false,
                                                                        Dictionary<string, string> proxies = null,
                                                                        dynamic token = null,
                                                                        string revision = null,
                                                                        bool local_files_only = false,
                                                                        string subfolder = "",
                                                                        Dictionary<string, dynamic> kwargs = null)
        {
            var commit_hash = kwargs.GetValueOrDefault("_commit_hash");

            var resolved_config_file = await hub.cached_file(pretrained_model_name_or_path, tokenization_utils_base.TOKENIZER_CONFIG_FILE,
                                                            cache_dir: cache_dir,
                                                            force_download: force_download,
                                                            proxies: proxies,
                                                            token: token,
                                                            revision: revision,
                                                            local_files_only: local_files_only,
                                                            subfolder: subfolder,
                                                            _raise_exceptions_for_gated_repo: false,
                                                            _raise_exceptions_for_missing_entries: false,
                                                            _raise_exceptions_for_connection_errors: false,
                                                            _commit_hash: commit_hash
                                                            );



            if (resolved_config_file is null)
            {
                LogHelper.LogInfo("Could not locate the tokenizer configuration file, will try to use the model config instead.");

                return new Dictionary<string, dynamic>();
            }

            commit_hash = hub.extract_commit_hash(resolved_config_file, commit_hash);

            var result = FileHelper.ReadFileAsJson(resolved_config_file);

            result["_commit_hash"] = commit_hash;

            return result;
        }
    }
}
