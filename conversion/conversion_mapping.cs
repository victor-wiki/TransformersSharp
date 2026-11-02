using SharpUtility.Extension;
using SharpUtility.Helper;
using TransformersSharp.core_model_loading;
using TransformersSharp.modeling_utils;
using TransformersSharp.quantizers;

namespace TransformersSharp.conversion
{
    public class conversion_mapping
    {
        public static HashSet<string> USER_REGISTERED_MAPPINGS { get; set; } = new HashSet<string>();
        private static Dictionary<string, List<WeightTransform>> _checkpoint_conversion_mapping_cache = null;
        private static readonly Dictionary<string, string> _MODEL_TO_CONVERSION_PATTERN = new Dictionary<string, string>()
        {
            // Mixtral-style MoE
            { "minimax", "mixtral"},
            { "minimax_m2", "mixtral"},
            // Qwen2-style MoE
            {"afmoe", "qwen2_moe"},
            {"deepseek_v2", "qwen2_moe"},
            {"deepseek_v3", "qwen2_moe"},
            {"deepseek_v32", "qwen2_moe"},
            {"dots1", "qwen2_moe"},
            {"ernie4_5_moe", "qwen2_moe"},
            {"glm4_moe", "qwen2_moe"},
            {"glm4_moe_lite", "qwen2_moe"},
            {"glm_moe_dsa", "qwen2_moe"},
            {"glm4v_moe", "qwen2_moe"},
            {"longcat_flash", "qwen2_moe"},
            {"solar_open", "qwen2_moe"},
            {"mellum", "qwen2_moe"},
            {"qwen3_moe", "qwen2_moe"},
            {"qwen3_omni_moe", "qwen2_moe"},
            {"qwen3_omni_moe_thinker", "qwen2_moe"},
            {"qwen3_next", "qwen2_moe"},
            {"hunyuan_v1_moe", "qwen2_moe"},
            {"flex_olmo", "qwen2_moe"},
            {"olmoe", "qwen2_moe"},
            {"exaone_moe", "qwen2_moe"},
            {"cohere2_moe", "qwen2_moe"},
            {"rt_detr_v2", "rt_detr"},
            {"pp_doclayout_v2", "rt_detr"},
            {"pp_doclayout_v3", "rt_detr"},
            {"sam3_tracker_video", "sam3_tracker"},
            {"AltCLIPVisionModel", "CLIPVisionModel"},
            {"ChineseCLIPVisionModel", "CLIPVisionModel"},
            {"CLIPSegVisionModel", "CLIPVisionModel"},
            {"MetaClip2VisionModel", "CLIPVisionModel"},
            {"mlcd_vision", "CLIPVisionModel"},
            {"mlcd", "CLIPVisionModel"},
            {"SiglipVisionModel", "CLIPVisionModel"},
            {"Siglip2VisionModel", "CLIPVisionModel"},
            {"xCLIPVisionModel", "CLIPVisionModel"},
            {"CLIPSegTextModel", "CLIPTextModel"},
            {"MetaClip2TextModel", "CLIPTextModel"},
            {"SiglipTextModel", "CLIPTextModel"},
            {"Siglip2TextModel", "CLIPTextModel"},
            {"xCLIPTextModel", "CLIPTextModel"},
            {"aria", "llava"},
            {"paligemma", "llava"},
            {"aya_vision", "llava"},
            {"got_ocr2", "llava"},
            {"gemma3", "llava"},
            {"internvl", "llava"},
            {"vipllava", "llava"},
            {"mistral3", "llava"},
            {"pp_chart2table", "llava"},
            {"voxtral", "qwen2_audio"},
            {"voxtral_realtime", "qwen2_audio"},
            {"audioflamingo3", "qwen2_audio"},
            {"glmasr", "qwen2_audio"},
            {"musicflamingo", "qwen2_audio"},
            {"granite_speech_plus", "granite_speech"},
            {"granitemoeshared", "granitemoe"},
            {"granitemoehybrid", "granitemoe"},
            {"gemma3n_text", "qwen3_5_text"},
            {"qwen3_5_moe_text", "qwen3_5_text"},
            {"llava_next_video", "llava_next"},
            {"llava_onevision", "llava_next"},
            // class-based mappings
            {"AriaModel", "LlavaModel"},
            {"PaliGemmaModel", "LlavaModel"},
            {"AyaVisionModel", "LlavaModel"},
            {"GotOcr2Model", "LlavaModel"},
            {"Gemma3Model", "LlavaModel"},
            {"InternVLModel", "LlavaModel"},
            {"VipLlavaModel", "LlavaModel"},
            {"Mistral3Model", "LlavaModel"},
            {"PPChart2TableModel", "LlavaModel"},
            {"LlavaNextModel", "LlavaModel"},
            {"LlavaNextVideoModel", "LlavaModel"},
            {"LlavaOnevisionModel", "LlavaModel"},
            {"FuyuModel", "LlavaModel"},
            {"MllamaModel", "LlavaModel"},
            {"VoxtralModel", "Qwen2AudioModel"},
            {"VoxtralRealtimeModel", "Qwen2AudioModel"},
            {"AudioFlamingo3Model", "Qwen2AudioModel"},
            {"GlmAsrModel", "Qwen2AudioModel"},
            {"MusicFlamingoModel", "Qwen2AudioModel"},
            {"GraniteSpeechPlusModel", "GraniteSpeechModel"},
            {"MaskFormerDetrDecoder", "DetrModel"},
            {"Qwen2_5_VLModel", "Qwen2VLModel"},
            {"Qwen2_5_VLForConditionalGeneration", "Qwen2VLForConditionalGeneration"},
            {"Tipsv2VisionBackbone", "Tipsv2VisionModel"},
            // ViT-style vision models (old HuggingFace checkpoint format → new modular format)
            {"ASTModel", "ViTModel"},
            {"BeitModel", "ViTModel"},
            {"DeiTModel", "ViTModel"},
            {"IJepaModel", "ViTModel"},
            {"ViTMAEModel", "ViTModel"},
            {"ViTMSNModel", "ViTModel"},
            { "VivitModel", "ViTModel"},
};

        /// <summary>
        ///  Collect the ordered list of weight transforms for `model` (used during
        ///  loading and, when reversed, during saving).
        /// </summary>
        /// <param name="model"></param>
        /// <param name="key_mapping"></param>
        /// <param name="hf_quantizer"></param>
        /// <param name="add_legacy"></param>
        /// <returns></returns>
        public static List<WeightTransform> get_model_conversion_mapping(PreTrainedModel model, Dictionary<string, string> key_mapping = null, HfQuantizer hf_quantizer = null, bool add_legacy = true)
        {
            // note: this function is used in PEFT, so changing the API requires coordination
            var weight_conversions = new List<WeightTransform>();

            // Load models with explicit, user-provided key mapping
            if (key_mapping is not null)
            {
                foreach (var item in key_mapping)
                {
                    weight_conversions.Add(new WeightRenaming(source_patterns: new List<string>() { item.Key }, target_patterns: new List<string>() { item.Value }));
                }
            }

            // Maps each identifier (class name or model_type) to the module paths that have
            // already claimed it.  A later module is skipped only when one of those paths is
            // an ancestor of the current module path — siblings are never ancestors of each
            // other, so two sibling sub-models with the same model_type both get their own
            // scoped transforms.  A child is an ancestor of everything nested under it, which
            // prevents a parent's transforms from being duplicated with a scoped copy for the child.
            var seen_identifiers = new Dictionary<string, List<string>>();

            foreach (var (module_name, submodule) in model.named_modules())
            {
                // Skip if it's not a submodel
                if (!(submodule is PreTrainedModel))
                {
                    continue;
                }

                var class_name = submodule.GetType().Name;
                string model_type = (submodule as PreTrainedModel).config.model_type;

                // Skip it if it's custom code and it was NOT registered by the user directly: it may have the same `model_type`/ClassName
                // as a native model inside the library, but it uses custom modeling so it should not share the conversions
                if ((submodule as PreTrainedModel).is_custom_code() && !USER_REGISTERED_MAPPINGS.Contains(class_name) && !USER_REGISTERED_MAPPINGS.Contains(model_type))
                {
                    continue;
                }

                seen_identifiers[class_name] = new List<string>();

                // Skip if an ancestor already claimed this class (its unscoped transforms already cover this subtree).
                if (seen_identifiers[class_name].Any(item => item == "" || module_name.StartsWith(item + ".")))
                {
                    continue;
                }

                // Class name takes priority — a class-specific mapping bypasses the model_type
                // deduplication check (e.g. LlavaModel nested inside LlavaForConditionalGeneration
                // must still get its own scoped mapping even after "llava" is marked seen).
                var conversions = get_checkpoint_conversion_mapping(class_name);
                var found_via_class = conversions is not null;

                if (!found_via_class)
                {
                    seen_identifiers[model_type] = new List<string>();

                    // Same ancestor check as above, but via model_type for modules without a class-specific mapping.
                    if (!string.IsNullOrEmpty(model_type) && seen_identifiers[model_type].Any(seen => seen == "" || module_name.StartsWith(seen + ".")))
                    {
                        continue;
                    }

                    if (model_type is not null)
                    {
                        conversions = get_checkpoint_conversion_mapping(model_type);
                    }
                }

                if (conversions is null)
                {
                    continue;
                }

                var is_root_model = module_name == "";

                if (!is_root_model)
                {
                    // Scope each transform so it only matches keys under this sub-module's prefix - but we still allow to
                    // arbitrary add/remove base_model_prefix to load ForXXX model from BaseModel and the opposite
                    // Note that we need 2 removeprefix calls here, as only one level of nesting would not have the ending dot to module_name
                    var scope_prefix = module_name.RemovePrefix(model.base_model_prefix);
                    scope_prefix = scope_prefix.RemovePrefix(".");

                    foreach (var transform in conversions)
                    {
                        transform.scope_prefix = scope_prefix;
                        transform.base_model_prefix = model.base_model_prefix;
                    }
                }

                weight_conversions.AddRange(conversions);

                seen_identifiers[class_name].Add(module_name);

                // Only record model_type when the hit was via model_type. When the hit was via
                // class name, other sub-modules sharing the same model_type but without a
                // class-specific mapping (e.g. DetrModel under DetrForSegmentation) must still
                // be reachable so their base transforms are picked up and scoped.
                if (!found_via_class && !string.IsNullOrEmpty(model_type))
                {
                    seen_identifiers[model_type].Add(module_name);
                }
            }

            if (add_legacy)
            {
                weight_conversions.AddRange(get_checkpoint_conversion_mapping("legacy"));
            }

            // Let the quantizer rewrite / augment the conversion pipeline. This is where the
            // FP8 dequantizer (when `dequantize=True`) prepends a `Fp8Dequantize` op to
            // every existing converter so that per-block scales are applied *before* any
            // expert-merge / concat ops flatten the per-expert structure away.
            if (hf_quantizer is not null)
            {
                weight_conversions = hf_quantizer.update_weight_conversions(weight_conversions);
            }

            return weight_conversions;
        }

        public static List<WeightTransform> get_checkpoint_conversion_mapping(string model_type)
        {
            if (_checkpoint_conversion_mapping_cache is null)
            {
                _checkpoint_conversion_mapping_cache = _build_checkpoint_conversion_mapping();
            }

            return _checkpoint_conversion_mapping_cache.GetValueOrDefault(model_type);
        }

        private static List<WeightTransform> clone(IEnumerable<WeightTransform> data)
        {
            return data.Select(item => ObjectHelper.Clone(item) as WeightTransform).ToList();
        }

        private static Dictionary<string, List<WeightTransform>> _build_checkpoint_conversion_mapping()
        {
            var mapping = new Dictionary<string, List<WeightTransform>>
            {
                { "hy_v4", new List<WeightTransform>()
                    {
                        // General HC prefix which is dropped
                        new WeightRenaming(@"\.hc_pre\.hc_", ".hc_"),
                        // Attn gating + sinks
                        new WeightRenaming(@"\.learnable_sink_param$", ".sinks"),
                        new WeightRenaming(@"\.linear_gate", ".gate_proj"),
                        // Follow DSv4 HC standards
                        new WeightRenaming(@"\.hc_attn_layer\.hc_fn", ".attn_hc.fn"),
                        new WeightRenaming(@"\.hc_attn_layer\.hc_base", ".attn_hc.base"),
                        new WeightRenaming(@"\.hc_attn_layer\.hc_scale", ".attn_hc.scale"),
                        new WeightRenaming(@"\.hc_mlp_layer\.hc_fn", ".ffn_hc.fn"),
                        new WeightRenaming(@"\.hc_mlp_layer\.hc_base", ".ffn_hc.base"),
                        new WeightRenaming(@"\.hc_mlp_layer\.hc_scale", ".ffn_hc.scale"),
                        new WeightRenaming(@"\.hc_head_fn", ".hc_fn"),
                        new WeightRenaming(@"\.hc_head_base", ".hc_base"),
                        new WeightRenaming(@"\.hc_head_scale", ".hc_scale")
                    }
                },
                // Cosmos3 Edge's composite checkpoint stores its dense reasoner text tower as conventional attention + MLP
                // blocks. The visual/projector tensors already use their native module names and intentionally need no mapping.
                { "cosmos3_edge", new List<WeightTransform>()
                    {
                        new WeightRenaming(@"^embed_tokens\.", "model.language_model.embed_tokens."),
                        new WeightRenaming(@"^norm\.", "model.language_model.norm."),
                        new WeightRenaming(@"^layers\.", "model.language_model.layers."),
                        new WeightRenaming(@"\.self_attn\.to_q\.", ".self_attn.q_proj."),
                        new WeightRenaming(@"\.self_attn\.to_k\.", ".self_attn.k_proj."),
                        new WeightRenaming(@"\.self_attn\.to_v\.", ".self_attn.v_proj."),
                        new WeightRenaming(@"\.self_attn\.to_out\.", ".self_attn.o_proj."),
                        new WeightRenaming(@"\.mlp\.up_proj\.", ".mlp.fc1."),
                        new WeightRenaming(@"\.mlp\.down_proj\.", ".mlp.fc2.")
                    }
                },
                { "inkling_mm_model", new List<WeightTransform>()
                    {
                        new WeightRenaming(source_patterns : @"model\.llm\.layers", target_patterns : @"model.language_model.layers"),
                        new WeightRenaming(
                            source_patterns : @"model\.llm\.embed_norm\.weight",
                            target_patterns : @"model.language_model.embed_norm.weight"
                        ),
                        new WeightRenaming(
                            source_patterns : @"model\.llm\.embed\.weight",
                            target_patterns : @"model.language_model.embed_tokens.weight"
                        ),
                        new WeightRenaming(
                            source_patterns : @"model\.llm\.norm\.weight", target_patterns : @"model.language_model.norm.weight"
                        ),
                        new WeightRenaming(source_patterns : @"model\.llm\.unembed\.weight", target_patterns : @"lm_head.weight"),
                        new WeightRenaming(source_patterns : @"model\.audio\.", target_patterns : @"model.audio_tower."),
                        new WeightRenaming(source_patterns : @"model\.visual", target_patterns : @"model.vision_tower"),              
                        // Vision encoder internals (run after the tower namespace renames)
                        new WeightRenaming(
                            source_patterns : @"vision_tower.layers.linear_(\d+)",
                            target_patterns : @"vision_tower.encoder_layers.\1.projection"
                        ),
                        new WeightRenaming(
                            source_patterns : @"vision_tower.layers.norm_(\d+)",
                            target_patterns : @"vision_tower.encoder_layers.\1.layer_norm"
                        ),
                        // Audio tower internals. These run AFTER the generic `model.audio.` -> `model.audio_tower.`
                        // rename above and substring-match its output. The audio dMel embedding moved from
                        // `audio.encoder` to an `InklingAudioModelEmbeddings` submodule, and `final_norm` was
                        // renamed to `norm`.
                        new WeightRenaming(
                            source_patterns : @"audio_tower.encoder.weight",
                            target_patterns : @"audio_tower.embed_audio_tokens.embed_audio_tokens.weight"
                        ),
                        new WeightRenaming(
                            source_patterns : @"audio_tower.final_norm.weight", target_patterns : @"audio_tower.norm.weight"
                        ),
                        // MoE and MLP
                        // no Transpose ops here: the TP loader shards the raw tensor but validates the shard
                        // shape on the target param, so dim-permuting conversions break sharded loads cc @cyril
                        new WeightConverter(
                            source_patterns :["shared_w13_weight" ],
                            target_patterns : ["gate_proj", "up_proj" ],
                            operations : [new Interleave(dim : 1), new Chunk(dim : 1) ]
                        ),
                        new WeightRenaming(source_patterns : @"shared_w2_weight", target_patterns : @"down_proj"),
                        new WeightConverter(
                            source_patterns : ["mlp.experts.w13_weight"],
                            target_patterns : ["mlp.experts.gate_up_proj"],
                            operations : [new Interleave(dim: 1)]
                        ),
                        new WeightRenaming(source_patterns : @"mlp.experts.w2_weight", target_patterns : @"mlp.experts.down_proj"),
                        new WeightConverter(
                            source_patterns :[ "mlp.w13_dn.weight" ],
                            target_patterns : ["mlp.gate_proj.weight", "mlp.up_proj.weight" ],
                            operations : [new Interleave(dim : 0), new Chunk(dim : 0) ]
                        ),
                        new WeightRenaming(source_patterns : @"mlp.w2_md.weight", target_patterns : @"mlp.down_proj.weight"),
                        new WeightRenaming(source_patterns : @"mlp.gate.bias", target_patterns : @"mlp.gate.e_score_correction_bias"),
                        // Attn
                        new WeightRenaming(source_patterns : @"attn\.wq_du", target_patterns : @"self_attn.q_proj"),
                        new WeightRenaming(source_patterns : @"attn\.wk_dv", target_patterns : @"self_attn.k_proj"),
                        new WeightRenaming(source_patterns : @"attn\.wv_dv", target_patterns : @"self_attn.v_proj"),
                        new WeightRenaming(source_patterns : @"attn\.wr_du", target_patterns : @"self_attn.r_proj"),
                        new WeightRenaming(source_patterns : @"attn\.wo_ud", target_patterns : @"self_attn.o_proj"),
                        new WeightRenaming(source_patterns : @"\.attn\.q_norm", target_patterns : @".self_attn.q_norm"),
                        new WeightRenaming(source_patterns : @"\.attn\.k_norm", target_patterns : @".self_attn.k_norm"),
                        new WeightRenaming(source_patterns : @"\.attn\.k_sconv", target_patterns : @".self_attn.k_sconv.conv1d"),
                        new WeightRenaming(source_patterns : @"\.attn\.v_sconv", target_patterns : @".self_attn.v_sconv.conv1d"),
                        new WeightRenaming(source_patterns : @"\.attn\.rel_logits_proj", target_patterns : @".self_attn.rel_logits_proj"),
                        new WeightRenaming(source_patterns : @"attn_sconv\.weight$", target_patterns : @"attn_sconv.conv1d.weight"),
                        new WeightRenaming(source_patterns : @"mlp_sconv\.weight$", target_patterns : @"mlp_sconv.conv1d.weight"),
                        new WeightRenaming(source_patterns : @"mlp_norm", target_patterns : @"post_attention_layernorm"),
                        new WeightRenaming(source_patterns : @"attn_norm", target_patterns : @"input_layernorm")
                     }
                },
                { "GPTNeoXForCausalLM", new List<WeightTransform>()
                        {
                            new WeightRenaming(source_patterns : @"^embed_out\.", target_patterns : "lm_head."),
                        }
                },
                { "axk2", new List<WeightTransform>()
                   {
                        // The A.X-K2 hub checkpoints store the routed experts as individual `experts.{i}` projections
                        // (DeepSeek-V3 layout); the model packs them into the stacked expert tensors.
                        new WeightConverter( source_patterns: [
                        "mlp.experts.*.gate_proj.weight",
                        "mlp.experts.*.up_proj.weight"
                        ],
                            target_patterns: [ "mlp.experts.gate_up_proj" ],
                            operations : [new MergeModulelist(dim : 0), new Concatenate(dim : 1) ]
                        ),
                        new WeightConverter(
                            source_patterns: "mlp.experts.*.down_proj.weight",
                            target_patterns: "mlp.experts.down_proj",
                            operations : [new MergeModulelist(dim : 0)]
                        ),
                        // The gated norms store their low-rank gate MLP as `W_down` / `W_up`; the model reuses `CLIPMLP`
                        // (`fc1` / `fc2`). Bridge the names on load (and back on save). Patterns are unanchored (no
                        // surrounding dots) so the same rename also normalizes the bare module names in an fp8 checkpoint's
                        // `modules_to_not_convert` (`W_down`/`W_up` -> `mlp.fc1`/`mlp.fc2`); a dot-anchored pattern would
                        // leave those bare names untouched and the gate MLP would be quantized by mistake.
                        new WeightRenaming(source_patterns: @"W_down", target_patterns: "mlp.fc1"),
                        new WeightRenaming(source_patterns: @"W_up", target_patterns: "mlp.fc2"),
                        // The released checkpoints fuse the query up-projection and the attention output gate into a
                        // single `q_b_proj` (vLLM layout); the model keeps it fused under the clearer name `q_gate_proj`
                        // and splits the activation in the forward. A plain rename (kept fp8-safe: no weight split, and
                        // the prefix also renames the `weight_scale_inv` companion).
                        new WeightRenaming(source_patterns: @"self_attn\.q_b_proj\.", target_patterns: "self_attn.q_gate_proj.")
                    }
                },
                { "gemma4_unified", new List<WeightTransform>()
                    {
                        new WeightRenaming(source_patterns : @"vision_embedder\.patch_ln1", target_patterns : "embed_vision.patch_ln1"),
                        new WeightRenaming(
                            source_patterns : @"vision_embedder\.patch_dense", target_patterns : "embed_vision.patch_dense"
                        ),
                        new WeightRenaming(source_patterns : @"vision_embedder\.patch_ln2", target_patterns : "embed_vision.patch_ln2"),
                        new WeightRenaming(
                            source_patterns : @"vision_embedder\.pos_embedding", target_patterns : "embed_vision.pos_embedding"
                        ),
                        new WeightRenaming(source_patterns : @"vision_embedder\.pos_norm", target_patterns : "embed_vision.pos_norm"),
                        new WeightRenaming(
                            source_patterns : @"embed_vision\.embedding_projection",
                            target_patterns : "embed_vision.multimodal_embedder.embedding_projection"
                        )
                    }
                },
                { "radio", new List<WeightTransform>()
                    {
                        new WeightRenaming("radio_model.model.patch_generator.video_embedder", "embeddings.video_patch_projection"),
                        new WeightRenaming("radio_model.model.patch_generator.embedder", "embeddings.patch_projection"),
                        new WeightRenaming("radio_model.model.patch_generator.pos_embed", "embeddings.position_embedding"),
                        new WeightRenaming("radio_model.model.patch_generator.cls_token.token", "embeddings.cls_register_token"),
                        new WeightRenaming("radio_model.model.blocks", "encoder.layer"),
                        new WeightRenaming("attn.proj", "attention.output.dense"),
                        new WeightRenaming("radio_model.input_conditioner", "input_conditioner"),
                        new WeightRenaming("radio_model.summary_idxs", "summary_idxs"),
                        new WeightConverter(
                            source_patterns : ["attn.qkv" ],
                            target_patterns : [
                                "attention.attention.query",
                                "attention.attention.key",
                                "attention.attention.value",
                            ],
                            operations : [new Chunk(dim : 0)]
                        )
                    }
                },
                { "hrm_text", new List<WeightTransform>()
                    {
                            new WeightConverter(
                                source_patterns : [ "mlp.gate_up_proj.weight" ],
                                target_patterns : ["mlp.gate_proj.weight", "mlp.up_proj.weight" ],
                                operations : [new Chunk(dim : 0)]
                            ),
                            new WeightConverter(
                                source_patterns :[ "attn.gqkv_proj.weight" ],
                                target_patterns :  [
                                    "self_attn.gate_proj.weight",
                                    "self_attn.q_proj.weight",
                                    "self_attn.k_proj.weight",
                                    "self_attn.v_proj.weight"
                                ],
                                operations : [new Chunk(dim : 0)]
                            ),
                            new WeightRenaming(source_patterns : @"\.attn\.o_proj\.", target_patterns : ".self_attn.o_proj.")
                    }
                },
                { "hunyuan_vl", new List<WeightTransform>()
                    {
                            new WeightRenaming(source_patterns : "mlp.dense_h_to_4h", target_patterns : "mlp.fc1"),
                            new WeightRenaming(source_patterns : "mlp.dense_4h_to_h", target_patterns : "mlp.fc2"),
                            new WeightRenaming(
                                source_patterns : @"^vit\.layers\.(\d+)\.input_layernorm\.",
                                target_patterns : @"vit.layers.\1.layer_norm1."
                            ),
                            new WeightRenaming(
                                source_patterns : @"^vit\.layers\.(\d+)\.post_attention_layernorm\.",
                                target_patterns : @"vit.layers.\1.layer_norm2."
                            ),
                            new WeightRenaming(source_patterns : @"perceive\.proj\.0\.", target_patterns : "perceive.proj_conv."),
                            new WeightRenaming(source_patterns : @"perceive\.proj\.2\.", target_patterns : "perceive.proj_out."),
                            new WeightRenaming(source_patterns : @"perceive\.", target_patterns : "patch_merger."),
                            new WeightRenaming(
                                source_patterns : @"^model(?!\.(language_model|vit|vision_tower))",
                                target_patterns : "model.language_model"
                            ),
                            new WeightRenaming(source_patterns : @"^model\.vit", target_patterns : "model.vision_tower"),
                            new WeightRenaming(source_patterns : @"^vit", target_patterns : "model.vision_tower")
                    }
                },
                { "ViTModel", new List<WeightTransform>()
                    {
                            new WeightRenaming(@"encoder\.layer\.", "layers."),
                            new WeightRenaming("attention.query", "q_proj"),
                            new WeightRenaming("attention.key", "k_proj"),
                            new WeightRenaming("attention.value", "v_proj"),
                            new WeightRenaming("attention.output.dense", "attention.o_proj"),
                            new WeightRenaming("intermediate.dense", "mlp.fc1"),
                            new WeightRenaming("output.dense", "mlp.fc2")
                    }
                },
                { "ViTMSNForImageClassification", new List<WeightTransform>() {
                    new WeightRenaming(@"^encoder\.", "vit.encoder.")
                }},
                { "ViTMAEForPreTraining", new List<WeightTransform>() {
                            new WeightRenaming("attention.query", "q_proj"),
                            new WeightRenaming("attention.key", "k_proj"),
                            new WeightRenaming("attention.value", "v_proj"),
                            new WeightRenaming("attention.output.dense", "attention.o_proj"),
                            new WeightRenaming("intermediate.dense", "mlp.fc1"),
                            new WeightRenaming("output.dense", "mlp.fc2")
                } },
                { "BeitBackbone", new List<WeightTransform>() {
                            new WeightRenaming(@"^fpn1\.0\.", "fpn.fpn1.conv_transpose1."),
                            new WeightRenaming(@"^fpn1\.1\.", "fpn.fpn1.normalization."),
                            new WeightRenaming(@"^fpn1\.3\.", "fpn.fpn1.conv_transpose2."),
                            new WeightRenaming(@"^fpn2\.0\.", "fpn.fpn2."),
                            new WeightRenaming(@"^encoder\.layer\.", "beit.encoder.layer."),
                            new WeightRenaming(@"^embeddings\.", "beit.embeddings."),
                            new WeightRenaming("attention.query", "q_proj"),
                            new WeightRenaming("attention.key", "k_proj"),
                            new WeightRenaming("attention.value", "v_proj"),
                            new WeightRenaming("attention.output.dense", "attention.o_proj"),
                            new WeightRenaming("intermediate.dense", "mlp.fc1"),
                            new WeightRenaming("output.dense", "mlp.fc2")
                }},
                { "BeitForSemanticSegmentation",new List<WeightTransform>() {
                            new WeightRenaming(@"(?<!psp_modules\.[0-9]\.1\.)bn\.", "normalization."),
                            new WeightRenaming(@"(?<!psp_modules\.[0-9]\.1\.)conv\.weight", "convolution.weight"),
                            new WeightRenaming(@"^fpn1\.0\.", "fpn.fpn1.conv_transpose1."),
                            new WeightRenaming(@"^fpn1\.1\.", "fpn.fpn1.normalization."),
                            new WeightRenaming(@"^fpn1\.3\.", "fpn.fpn1.conv_transpose2."),
                            new WeightRenaming(@"^fpn2\.0\.", "fpn.fpn2."),
                            new WeightRenaming("decode_head.bottleneck.", "decode_head.psp_bottleneck."),
                            new WeightRenaming(
                                @"decode_head\.psp_modules\.(\d+)\.1\.conv\.weight",
                                @"decode_head.psp_modules.blocks.\1.conv.convolution.weight"
                            ),
                            new WeightRenaming(
                                @"decode_head\.psp_modules\.(\d+)\.1\.bn\.",
                                @"decode_head.psp_modules.blocks.\1.conv.normalization."
                            )
                } },
                { "lw_detr",new List<WeightTransform>() {
                            new WeightRenaming("attention.attention.query", "attention.q_proj"),
                            new WeightRenaming("attention.attention.key", "attention.k_proj"),
                            new WeightRenaming("attention.attention.value", "attention.v_proj"),
                            new WeightRenaming("attention.output", "attention.o_proj")
                } },
                { "SegformerModel",new List<WeightTransform>() {
                            new WeightRenaming(@"encoder.patch_embeddings.(\d+).", @"stages.\1.patch_embeddings."),
                            new WeightRenaming(@"encoder.block.(\d+).", @"stages.\1.blocks."),
                            new WeightRenaming(@"encoder.layer_norm.(\d+)", @"stages.\1.layer_norm"),
                            new WeightRenaming("attention.this.query", "attention.q_proj"),
                            new WeightRenaming("attention.this.key", "attention.k_proj"),
                            new WeightRenaming("attention.this.value", "attention.v_proj"),
                            new WeightRenaming("attention.this.sr", "attention.sequence_reduction.sequence_reduction"),
                            new WeightRenaming("attention.this.layer_norm", "attention.sequence_reduction.layer_norm"),
                            new WeightRenaming("attention.output.dense", "attention.o_proj"),
                            new WeightRenaming("mlp.dense1", "mlp.fc1"),
                            new WeightRenaming("mlp.dense2", "mlp.fc2"),
                            new WeightRenaming("layer_norm_1", "layernorm_before"),
                            new WeightRenaming("layer_norm_2", "layernorm_after")
                } },
                { "SegformerForSemanticSegmentation",new List<WeightTransform>() { new WeightRenaming("decode_head.linear_c", "decode_head.linear_projections") } },
                { "swin",new List<WeightTransform>() {
                            new WeightRenaming("attention.this.query", "attention.q_proj"),
                            new WeightRenaming("attention.this.key", "attention.k_proj"),
                            new WeightRenaming("attention.this.value", "attention.v_proj"),
                            new WeightRenaming(
                                "attention.this.relative_position_bias_table",
                                "attention.relative_position_bias.relative_position_bias_table"
                            ),
                            new WeightRenaming("attention.output.dense", "attention.o_proj"),
                            new WeightRenaming("intermediate.dense", "mlp.fc1"),
                            new WeightRenaming("output.dense", "mlp.fc2")
                } },
                { "SwinBackbone",new List<WeightTransform>() {
                            new WeightRenaming(@"^encoder\.", "swin.encoder."),
                            new WeightRenaming(@"^embeddings\.", "swin.embeddings.")
                } },
                { "altclip" ,new List<WeightTransform>() {
                            new WeightRenaming(source_patterns: @"layer\.", target_patterns: "layers."),
                } },
                { "kimi_k25",new List<WeightTransform>() {
                            // Same as llava, add `model` as prefix if needed
                            new WeightRenaming(source_patterns : @"language_model.model", target_patterns : "model.language_model"),
                            new WeightRenaming(source_patterns : @"language_model.lm_head", target_patterns : "lm_head"),
                            // norm/fc/wo renames come before encoder/blocks renames so their source
                            // patterns match the original checkpoint format (vision_tower.encoder.blocks.X.*)
                            new GroupWeightRename(
                                source_patterns : [
                                    @"vision_tower.encoder.blocks.(\d+).norm0",
                                    @"vision_tower.encoder.blocks.(\d+).norm1",
                                ],
                                target_patterns : [
                                    @"vision_tower.encoder.blocks.\1.norm1",
                                    @"vision_tower.encoder.blocks.\1.norm2",
                                ]
                            ),
                            new GroupWeightRename(
                                source_patterns : [
                                    @"vision_tower.encoder.blocks.(\d+).mlp.fc0",
                                    @"vision_tower.encoder.blocks.(\d+).mlp.fc1",
                                ],
                                target_patterns : [
                                    @"vision_tower.encoder.blocks.\1.mlp.fc1",
                                    @"vision_tower.encoder.blocks.\1.mlp.fc2",
                                ]
                            ),
                            new WeightRenaming(
                                source_patterns : @"vision_tower.encoder.blocks.(\d+).wo",
                                target_patterns : @"vision_tower.encoder.blocks.\1.attn.proj"
                            ),
                            new WeightRenaming(source_patterns : @"vision_tower.encoder", target_patterns : "model.vision_tower"),
                            // Rename projection modules
                            new WeightRenaming(source_patterns : @"mm_projector.proj.0", target_patterns : "model.mm_projector.in_proj"),
                            new WeightRenaming(source_patterns : @"mm_projector.proj.2", target_patterns : "model.mm_projector.out_proj"),
                            new WeightRenaming(source_patterns : @"blocks", target_patterns : "layers"),
                            new WeightRenaming(
                                source_patterns : @"vision_tower.patch_embed.pos_emb.weight",
                                target_patterns : "model.vision_tower.patch_embed.pos_emb.position_embeddings"
                            ),
                            // Unfuse qkv and apply rope permutation
                            new WeightConverter(
                                source_patterns : ["wqkv"],
                                target_patterns : [
                                    "attn.q_proj",
                                    "attn.k_proj",
                                    "attn.v_proj",
                                ],
                                operations : [
                                    new Chunk(dim:0),
                                    new PermuteForRope(subconfig_key:"vision_config", permute_layer_names:["q_proj", "k_proj"]),
                                ]
                            )
                } },
                { "deepseek_v4", new List<WeightTransform>(){
                            // General mid-key renames acting on several keys
                            new WeightRenaming(source_patterns : @"\.attn\.", target_patterns : @".self_attn."),
                            new WeightRenaming(source_patterns : @"\.ffn\.", target_patterns : @".mlp."),
                            new WeightRenaming(source_patterns : @"\.indexer\.compressor\.", target_patterns : @"\.compressor\.indexer\."),
                            // Leaf patterns
                            new WeightRenaming(source_patterns : @"^embed\.weight$", target_patterns : "embed_tokens.weight"),
                            new WeightRenaming(source_patterns : @"^head\.weight$", target_patterns : "lm_head.weight"),
                            new WeightRenaming(source_patterns : @"^hc_head_fn$", target_patterns : "hc_head.hc_fn"),
                            new WeightRenaming(source_patterns : @"^hc_head_base$", target_patterns : "hc_head.hc_base"),
                            new WeightRenaming(source_patterns : @"^hc_head_scale$", target_patterns : "hc_head.hc_scale"),
                            new WeightRenaming(source_patterns : @"\.attn_norm\.", target_patterns : @".input_layernorm."),
                            new WeightRenaming(source_patterns : @"\.ffn_norm\.", target_patterns : @".post_attention_layernorm."),
                            new WeightRenaming(source_patterns : @"\.hc_attn_fn$", target_patterns : @".attn_hc.fn"),
                            new WeightRenaming(source_patterns : @"\.hc_attn_base$", target_patterns : @".attn_hc.base"),
                            new WeightRenaming(source_patterns : @"\.hc_attn_scale$", target_patterns : @".attn_hc.scale"),
                            new WeightRenaming(source_patterns : @"\.hc_ffn_fn$", target_patterns : @".ffn_hc.fn"),
                            new WeightRenaming(source_patterns : @"\.hc_ffn_base$", target_patterns : @".ffn_hc.base"),
                            new WeightRenaming(source_patterns : @"\.hc_ffn_scale$", target_patterns : @".ffn_hc.scale"),
                            new WeightRenaming(source_patterns : @"\.attn_sink$", target_patterns : @".sinks"),
                            new WeightRenaming(
                                source_patterns : @"\.indexer\.weights_proj\.",
                                target_patterns : @"\.compressor\.indexer\.scorer\.weights_proj\."
                            ),
                            new WeightRenaming(source_patterns : @"\.indexer\.wq_b\.", target_patterns : @"\.compressor\.indexer\.q_b_proj\."),
                            new WeightRenaming(source_patterns : @"\.norm\.", target_patterns : @"\.kv_norm\."),
                            new WeightRenaming(source_patterns : @"\.ape$", target_patterns : @"\.position_bias"),
                            new WeightRenaming(source_patterns : @"\.wq_a\.", target_patterns : @".q_a_proj."),
                            new WeightRenaming(source_patterns : @"\.self_attn\.wq_b\.", target_patterns : @"\.self_attn\.q_b_proj\."),
                            new WeightRenaming(source_patterns : @"\.wkv\.", target_patterns : @".kv_proj."),
                            new WeightRenaming(source_patterns : @"\.wgate\.", target_patterns : @".gate_proj."),
                            new WeightRenaming(source_patterns : @"\.wo_a\.", target_patterns : @".o_a_proj."),
                            new WeightRenaming(source_patterns : @"\.wo_b\.", target_patterns : @".o_b_proj."),
                            new WeightRenaming(source_patterns : @"\.q_norm\.", target_patterns : @".q_a_norm."),
                            new WeightRenaming(source_patterns : @"\.gate\.bias$", target_patterns : @".gate.e_score_correction_bias"),
                            new WeightRenaming(source_patterns : @"\.shared_experts\.w1\.", target_patterns : @".shared_experts.gate_proj."),
                            new WeightRenaming(source_patterns : @"\.shared_experts\.w2\.", target_patterns : @".shared_experts.down_proj."),
                            new WeightRenaming(source_patterns : @"\.shared_experts\.w3\.", target_patterns : @".shared_experts.up_proj."),
                            new WeightConverter(
                                source_patterns : [
                                    @"\.experts.*.w1.weight",
                                    @"\.experts.*.w3.weight"
                                ],
                                target_patterns : [@"\.experts.gate_up_proj"],
                                operations : [new MergeModulelist(dim :0), new Concatenate(dim :1)]
                            ),
                            new WeightConverter(
                                source_patterns : @"\.experts.*.w2.weight",
                                target_patterns : @"\.experts.down_proj",
                                operations : [new MergeModulelist(dim :0)]
                            )
                } },
                { "glm5_next", new List<WeightTransform>(){
                            new WeightRenaming(
                                source_patterns : @"self_attn\.f_a_proj\.",
                                target_patterns : @"self_attn.forget_gate.f_a_proj."
                            ),
                            new WeightRenaming(
                                source_patterns : @"self_attn\.f_b_proj\.",
                                target_patterns : @"self_attn.forget_gate.f_b_proj."
                            ),
                            new WeightRenaming(
                                source_patterns : @"self_attn\.dt_bias",
                                target_patterns : @"self_attn.forget_gate.dt_bias"
                            ),
                            new WeightRenaming(
                                source_patterns : @"self_attn\.A_log",
                                target_patterns : @"self_attn.forget_gate.A_log"
                            ),
                            new WeightRenaming(source_patterns : "hc_attn_fn", target_patterns : "attn_hc.fn"),
                            new WeightRenaming(source_patterns : "hc_attn_base", target_patterns : "attn_hc.base"),
                            new WeightRenaming(source_patterns : "hc_attn_scale", target_patterns : "attn_hc.scale"),
                            new WeightRenaming(source_patterns : "hc_ffn_fn", target_patterns : "ffn_hc.fn"),
                            new WeightRenaming(source_patterns : "hc_ffn_base", target_patterns : "ffn_hc.base"),
                            new WeightRenaming(source_patterns : "hc_ffn_scale", target_patterns : "ffn_hc.scale"),
                            new WeightConverter(
                                source_patterns : [
                                    "mlp.experts.*.gate_proj.weight",
                                    "mlp.experts.*.up_proj.weight"
                                ],
                                target_patterns : ["mlp.experts.gate_up_proj"],
                                operations : [new MergeModulelist(dim :0), new Concatenate(dim :1)]
                            ),
                            new WeightConverter(
                                source_patterns : "mlp.experts.*.down_proj.weight",
                                target_patterns : "mlp.experts.down_proj",
                                operations : [new MergeModulelist(dim :0)]
                            ),
                            new WeightConverter(
                                source_patterns : [
                                    "self_attn.q_conv1d.weight",
                                    "self_attn.k_conv1d.weight",
                                    "self_attn.v_conv1d.weight"
                                ],
                                target_patterns : ["self_attn.conv1d.weight"],
                                operations : [new Concatenate(dim :0)]
                            )
                } },
                { "LlavaModel", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : @"^language_model.model", target_patterns : "language_model")
                } },
                { "llava", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : @"^language_model.lm_head", target_patterns : "lm_head"),
                            new WeightRenaming(source_patterns : @"^language_model", target_patterns : "model.language_model"),
                            new WeightRenaming(source_patterns : @"^vision_tower", target_patterns : "model.vision_tower"),
                            new WeightRenaming(source_patterns : @"^multi_modal_projector", target_patterns : "model.multi_modal_projector")
                } },
                { "minimax_m3_vl", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : @"^language_model\.lm_head", target_patterns : "lm_head"),
                            new WeightRenaming(source_patterns : @"^language_model\.model\.", target_patterns : "model.language_model."),
                            new WeightRenaming(
                                source_patterns : @"^vision_tower\.vision_model\.embeddings\.patch_embedding\.",
                                target_patterns : "model.vision_tower.embeddings.proj."
                            ),
                            new WeightRenaming(
                                source_patterns : @"^vision_tower\.vision_model\.encoder\.layers\.",
                                target_patterns : "model.vision_tower.layers."
                            ),
                            new WeightRenaming(
                                source_patterns : @"^vision_tower\.vision_model\.pre_layrnorm\.",
                                target_patterns : "model.vision_tower.pre_layrnorm."
                            ),
                            new WeightRenaming(
                                source_patterns : @"^multi_modal_projector\.linear_1\.",
                                target_patterns : "model.multi_modal_projector.linear_1."
                            ),
                            new WeightRenaming(
                                source_patterns : @"^multi_modal_projector\.linear_2\.",
                                target_patterns : "model.multi_modal_projector.linear_2."
                            ),
                            new WeightRenaming(
                                source_patterns : @"^patch_merge_mlp\.linear_1\.",
                                target_patterns : "model.multi_modal_projector.merge_linear_1."
                            ),
                            new WeightRenaming(
                                source_patterns : @"^patch_merge_mlp\.linear_2\.",
                                target_patterns : "model.multi_modal_projector.merge_linear_2."
                            ),
                            new WeightRenaming(source_patterns : @"\.block_sparse_moe\.", target_patterns : @"\.mlp\."),
                            new WeightRenaming(
                                source_patterns : @"\.e_score_correction_bias", target_patterns : @"\.gate\.e_score_correction_bias"
                            ),
                            new WeightRenaming(
                                source_patterns : @"\.self_attn\.index_q_proj\.", target_patterns : ".self_attn.indexer.q_proj."
                            ),
                            new WeightRenaming(
                                source_patterns : @"\.self_attn\.index_k_proj\.", target_patterns : ".self_attn.indexer.k_proj."
                            ),
                            new WeightRenaming(
                                source_patterns : @"\.self_attn\.index_q_norm\.", target_patterns : ".self_attn.indexer.q_norm."
                            ),
                            new WeightRenaming(
                                source_patterns : @"\.self_attn\.index_k_norm\.", target_patterns : ".self_attn.indexer.k_norm."
                            ),
                            new WeightConverter(
                                source_patterns : [
                                    @"\.experts.*.w1.weight",
                                    @"\.experts.*.w3.weight"
                                ],
                                target_patterns : [@"\.experts.gate_up_proj"],
                                operations : [new MergeModulelist(dim :0), new Concatenate(dim :1)]
                            ),
                            new WeightConverter(
                                source_patterns : @"\.experts.*.w2.weight",
                                target_patterns : @"\.experts.down_proj",
                                operations : [new MergeModulelist(dim :0)]
                            ),
                            new WeightConverter(
                                source_patterns : [@"\.gate_proj.weight", @"\.up_proj.weight"],
                                target_patterns : [@"\.gate_up_proj.weight"],
                                operations : [new Concatenate(dim :0)]
                            )
                } },
                { "qwen2_audio", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : @"^language_model.model", target_patterns : "model.language_model"),
                            new WeightRenaming(source_patterns : @"^language_model.lm_head", target_patterns : "lm_head"),
                            new WeightRenaming(source_patterns : @"^audio_tower", target_patterns : "model.audio_tower"),
                            new WeightRenaming(source_patterns : @"^multi_modal_projector", target_patterns : "model.multi_modal_projector")
                } },
                { "Qwen2AudioModel", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : @"^language_model.model", target_patterns : "language_model")
                } },
                { "granite_speech", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : @"^language_model.model", target_patterns : "model.language_model"),
                            new WeightRenaming(source_patterns : @"^language_model.lm_head", target_patterns : "lm_head"),
                            new WeightRenaming(source_patterns : @"^encoder", target_patterns : "model.encoder"),
                            new WeightRenaming(source_patterns : @"^projector", target_patterns : "model.projector")
                } },
                // Legacy MoE weight names → standard ``@use_experts_implementation`` interface.
                { "granitemoe", new List<WeightTransform>(){
                            new WeightRenaming(
                                source_patterns : @"block_sparse_moe\.input_linear\.weight",
                                target_patterns : "block_sparse_moe.experts.gate_up_proj"
                            ),
                            new WeightRenaming(
                                source_patterns : @"block_sparse_moe\.output_linear\.weight",
                                target_patterns : "block_sparse_moe.experts.down_proj"
                            ),
                            new WeightRenaming(
                                source_patterns : @"block_sparse_moe\.router\.layer\.weight",
                                target_patterns : "block_sparse_moe.router.weight"
                            )
                } },
                { "GraniteSpeechModel", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : @"^language_model.model", target_patterns : "language_model")
                                } },
                                { "vibevoice_asr", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : @"^language_model.model", target_patterns : "model.language_model"),
                            new WeightRenaming(source_patterns : @"^language_model.lm_head", target_patterns : "lm_head"),
                            new WeightRenaming(
                                source_patterns : @"^acoustic_tokenizer_encoder", target_patterns : "model.acoustic_tokenizer_encoder"
                            ),
                            new WeightRenaming(
                                source_patterns : @"^semantic_tokenizer_encoder", target_patterns : "model.semantic_tokenizer_encoder"
                            ),
                            new WeightRenaming(source_patterns : @"^multi_modal_projector", target_patterns : "model.multi_modal_projector")
                } },
                { "VibeVoiceAsrModel", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : @"^language_model.model", target_patterns : "language_model"),
                } },
                { "llava_next", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : @"^language_model.lm_head", target_patterns : "lm_head"),
                            new WeightRenaming(source_patterns : @"^language_model", target_patterns : "model.language_model"),
                            new WeightRenaming(source_patterns : @"^vision_tower", target_patterns : "model.vision_tower"),
                            new WeightRenaming(source_patterns : @"^multi_modal_projector", target_patterns : "model.multi_modal_projector"),
                            new WeightRenaming(source_patterns : @"^image_newline", target_patterns : "model.image_newline")
                } },
                // Important to refer to classes by name, not model-type! Several classes share the same model type
                { "CLIPVisionModel", new List<WeightTransform>(){new PrefixChange(prefix_to_remove : "vision_model") } },
                { "CLIPTextModel", new List<WeightTransform>(){new PrefixChange(prefix_to_remove : "text_model") } },
                { "VideoLlavaModel", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : @"^language_model.model", target_patterns : "language_model")
                } },
                { "video_llava", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : @"^language_model.lm_head", target_patterns : "lm_head"),
                            new WeightRenaming(source_patterns : @"^language_model", target_patterns : "model.language_model"),
                            new WeightRenaming(source_patterns : @"^image_tower", target_patterns : "model.image_tower"),
                            new WeightRenaming(source_patterns : @"^video_tower", target_patterns : "model.video_tower"),
                            new WeightRenaming(source_patterns : @"^multi_modal_projector", target_patterns : "model.multi_modal_projector")
                } },
                { "fuyu", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : @"^language_model.lm_head", target_patterns : "lm_head"),
                            new WeightRenaming(source_patterns : @"^language_model", target_patterns : "model.language_model"),
                            new WeightRenaming(source_patterns : @"^vision_embed_tokens", target_patterns : "model.vision_embed_tokens")
                } },
                { "mllama", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : @"^language_model.lm_head", target_patterns : "lm_head"),
                            new WeightRenaming(source_patterns : @"^language_model", target_patterns : "model.language_model"),
                            new WeightRenaming(source_patterns : @"^vision_model", target_patterns : "model.vision_model"),
                            new WeightRenaming(source_patterns : @"^multi_modal_projector", target_patterns : "model.multi_modal_projector")
                } },
                { "Emu3Model", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : @"^text_model.model", target_patterns : "text_model")
                } },
                { "emu3", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : @"^text_model.lm_head", target_patterns : "lm_head"),
                            new WeightRenaming(source_patterns : @"^text_model", target_patterns : "model.text_model"),
                            new WeightRenaming(source_patterns : @"^vqmodel", target_patterns : "model.vqmodel")
                } },
                { "paddleocr_vl", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : @"^mlp_AR", target_patterns : "model.projector"),
                            new WeightRenaming(source_patterns : @"^visual", target_patterns : "model.visual"),
                            new WeightRenaming(
                                source_patterns : @"^model(?!(\.visual|\.projector|\.language_model))",
                                target_patterns : "model.language_model"
                            )
                } },
                { "Qwen2VLModel", new List<WeightTransform>(){
                            new PrefixChange(prefix_to_add : "language_model", model_prefix : "model")
                } },
                { "Qwen2VLForConditionalGeneration", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : @"^visual", target_patterns : "model.visual"),
                            new WeightRenaming(
                                source_patterns : @"^model(?!\.(language_model|visual))", target_patterns : "model.language_model"
                            )
                } },
                { "deepseek_ocr2", new List<WeightTransform>(){
                            new WeightRenaming(
                                source_patterns : @"sam_model\.blocks\.(\d+)\.norm1\.",
                                target_patterns : @"vision_tower.sam_encoder.layers.\1.layer_norm1."
                            ),
                            new WeightRenaming(
                                source_patterns : @"sam_model\.blocks\.(\d+)\.norm2\.",
                                target_patterns : @"vision_tower.sam_encoder.layers.\1.layer_norm2."
                            ),
                            new WeightRenaming(
                                source_patterns : @"sam_model\.blocks\.(\d+)\.attn\.",
                                target_patterns : @"vision_tower.sam_encoder.layers.\1.attn."
                            ),
                            new WeightRenaming(
                                source_patterns : @"sam_model\.blocks\.(\d+)\.mlp\.",
                                target_patterns : @"vision_tower.sam_encoder.layers.\1.mlp."
                            ),
                            new WeightRenaming(
                                source_patterns : @"sam_model\.patch_embed\.proj\.",
                                target_patterns : "vision_tower.sam_encoder.patch_embed.projection."
                            ),
                            new WeightRenaming(
                                source_patterns : @"sam_model\.pos_embed",
                                target_patterns : "vision_tower.sam_encoder.pos_embed"
                            ),
                            new WeightRenaming(
                                source_patterns : @"sam_model\.neck\.0\.",
                                target_patterns : "vision_tower.sam_encoder.neck.conv1."
                            ),
                            new WeightRenaming(
                                source_patterns : @"sam_model\.neck\.1\.",
                                target_patterns : "vision_tower.sam_encoder.neck.layer_norm1."
                            ),
                            new WeightRenaming(
                                source_patterns : @"sam_model\.neck\.2\.",
                                target_patterns : "vision_tower.sam_encoder.neck.conv2."
                            ),
                            new WeightRenaming(
                                source_patterns : @"sam_model\.neck\.3\.",
                                target_patterns : "vision_tower.sam_encoder.neck.layer_norm2."
                            ),
                            new WeightRenaming(
                                source_patterns : @"sam_model\.net_2\.",
                                target_patterns : "vision_tower.sam_encoder.proj.conv1."
                            ),
                            new WeightRenaming(
                                source_patterns : @"sam_model\.net_3\.",
                                target_patterns : "vision_tower.sam_encoder.proj.conv2."
                            ),
                            new WeightRenaming(
                                source_patterns : @"qwen2_model\.model\.model\.layers\.",
                                target_patterns : "vision_tower.vision_encoder.layers."
                            ),
                            new WeightRenaming(
                                source_patterns : @"qwen2_model\.model\.model\.norm\.",
                                target_patterns : "vision_tower.vision_encoder.norm."
                            ),
                            new WeightRenaming(
                                source_patterns : @"qwen2_model\.query_768\.",
                                target_patterns : "vision_tower.query_768_resolution."
                            ),
                            new WeightRenaming(
                                source_patterns : @"qwen2_model\.query_1024\.",
                                target_patterns : "vision_tower.query_1024_resolution."
                            ),
                            new WeightRenaming(
                                source_patterns : @"projector\.layers\.",
                                target_patterns : "multi_modal_projector."
                            ),
                            new WeightRenaming(source_patterns : @"view_seperator", target_patterns : "view_separator"),
                            new WeightRenaming(
                                source_patterns : @"(^|model\.)embed_tokens\.",
                                target_patterns : @"\1language_model.embed_tokens."
                            ),
                            new WeightRenaming(source_patterns : @"(^|model\.)layers\.", target_patterns : @"\1language_model.layers."),
                            new WeightRenaming(source_patterns : @"(^|model\.)norm\.", target_patterns : @"\1language_model.norm."),
                            new WeightConverter(
                                source_patterns : [
                                    "mlp.experts.*.gate_proj.weight",
                                    "mlp.experts.*.up_proj.weight"
                                ],
                                target_patterns : ["mlp.experts.gate_up_proj"],
                                operations : [new MergeModulelist(dim :0), new Concatenate(dim :1)]
                            ),
                            new WeightConverter(
                                source_patterns : "mlp.experts.*.down_proj.weight",
                                target_patterns : "mlp.experts.down_proj",
                                operations : [new MergeModulelist(dim :0)]
                            )
                } },
                { "step3p7", new List<WeightTransform>(){
                            // ---- Pass 1: top-level prefix renames ----
                            new WeightRenaming(source_patterns : @"^vision_model\.", target_patterns : "model.vision_model."),
                            new WeightRenaming(source_patterns : @"^vit_large_projector\.", target_patterns : "model.multi_modal_projector."),
                            // model.{embed_tokens,layers,norm}.* → model.language_model.* (explicit to avoid
                            // negative lookaheads that break process_target_pattern during reverse mapping)
                            new WeightRenaming(
                                source_patterns : @"^model\.embed_tokens\.", target_patterns : "model.language_model.embed_tokens."
                            ),
                            new WeightRenaming(source_patterns : @"^model\.layers\.", target_patterns : "model.language_model.layers."),
                            new WeightRenaming(source_patterns : @"^model\.norm\.", target_patterns : "model.language_model.norm."),
                            // ---- Pass 2: MoE renames ----
                            new WeightRenaming(source_patterns : @"\.moe\.gate\.weight$", target_patterns : ".mlp.gate.weight"),
                            new WeightRenaming(
                                source_patterns : @"\.moe\.router_bias$",
                                target_patterns : ".mlp.gate.e_score_correction_bias"
                            ),
                            // A plain `WeightRenaming`, so FP8's `update_weight_conversions` won't auto-extend it
                            // with a `weight_scale_inv` sibling the way it does for the `gate_up_proj`
                            // `WeightConverter` below — the explicit rename right after this one covers that instead.
                            new WeightRenaming(source_patterns : @"\.moe\.down_proj\.weight$", target_patterns : ".mlp.experts.down_proj"),
                            // `down_proj`'s FP8 dequant scale; not auto-added since the rename above isn't a `WeightConverter`.
                            new WeightRenaming(
                                source_patterns : @"\.moe\.down_proj\.weight_scale_inv$",
                                target_patterns : ".mlp.experts.down_proj_scale_inv"
                            ),
                            new WeightRenaming(source_patterns : @"\.share_expert\.", target_patterns : ".mlp.shared_experts."),
                            // ---- Tensor operations (run after all renames) ----
                            // MoE gate_proj + up_proj → gate_up_proj (already stacked per layer, concat dim :1)
                            new WeightConverter(
                                source_patterns : [@"moe.gate_proj.weight", @"moe.up_proj.weight"],
                                target_patterns : [@"mlp.experts.gate_up_proj"],
                                operations : [new Concatenate(dim :1)]
                            )
                } },
                // Scoped separately from "step3p7" above: bare substring patterns like `\.attn\.` -> `.self_attn.`
                // would otherwise also match the text decoder's `language_model.layers.*.self_attn.*` keys.
                { "step3p5_vision", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : @"^conv1\.weight$", target_patterns : "embeddings.patch_embedding.weight"),
                            new WeightRenaming(
                                source_patterns : @"^positional_embedding$",
                                target_patterns : "embeddings.position_embedding.weight"
                            ),
                            new WeightRenaming(source_patterns : @"^transformer\.resblocks\.", target_patterns : "layers."),
                            new WeightRenaming(source_patterns : @"^ln_pre\.", target_patterns : "pre_layernorm."),
                            new WeightRenaming(source_patterns : @"^vit_downsampler1\.", target_patterns : "downsampler1."),
                            new WeightRenaming(source_patterns : @"^vit_downsampler2\.", target_patterns : "downsampler2."),
                            new WeightRenaming(source_patterns : @"\.ls_1\.gamma$", target_patterns : ".lambda_1"),
                            new WeightRenaming(source_patterns : @"\.ls_2\.gamma$", target_patterns : ".lambda_2"),
                            new WeightRenaming(source_patterns : @"\.mlp\.c_fc\.", target_patterns : ".mlp.fc1."),
                            new WeightRenaming(source_patterns : @"\.mlp\.c_proj\.", target_patterns : ".mlp.fc2."),
                            new WeightRenaming(source_patterns : @"\.attn\.", target_patterns : ".self_attn."),
                            new WeightRenaming(source_patterns : @"\.ln_1\.", target_patterns : ".layernorm_before."),
                            new WeightRenaming(source_patterns : @"\.ln_2\.", target_patterns : ".layernorm_after."),
                            // Unfuse qkv and apply rope permutation.
                            new WeightConverter(
                                source_patterns : [@"attn\.in_proj_weight"],
                                target_patterns : [
                                    @"attn.q_proj.weight",
                                    @"attn.k_proj.weight",
                                    @"attn.v_proj.weight"
                                ],
                                operations : [
                                    new Chunk(dim :0),
                                    new PermuteForRope(subconfig_key :"vision_config", permute_layer_names :["q_proj", "k_proj"]),
                                ]
                            ),
                            new WeightConverter(
                                source_patterns : [@"attn\.in_proj_bias"],
                                target_patterns : [
                                    @"attn.q_proj.bias",
                                    @"attn.k_proj.bias",
                                    @"attn.v_proj.bias",
                                ],
                                operations : [
                                    new Chunk(dim :0),
                                    new PermuteForRope(subconfig_key :"vision_config", permute_layer_names :["q_proj", "k_proj"]),
                                ]
                            )
                } },
                { "colqwen2", new List<WeightTransform>(){ new PrefixChange(prefix_to_remove : "model", model_prefix : "vlm") } },
                {"shieldgemma2", new List<WeightTransform>(){ new PrefixChange(prefix_to_add : "model", model_prefix : "model")} },
                {"timm_wrapper", new List<WeightTransform>(){ new PrefixChange(prefix_to_add : "timm_model")} },
                {"pi0", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : @"state_proj", target_patterns : "embed_action_time.state_proj"),
                            new WeightRenaming(source_patterns : @"action_in_proj", target_patterns : "embed_action_time.action_in_proj"),
                            new WeightRenaming(
                                source_patterns : @"action_time_mlp_in", target_patterns : "embed_action_time.action_time_mlp_in"
                            ),
                            new WeightRenaming(
                                source_patterns : @"action_time_mlp_out", target_patterns : "embed_action_time.action_time_mlp_out"
                            ),
                            new WeightRenaming(source_patterns : @"^paligemma_with_expert.paligemma.model", target_patterns : "model.vlm"),
                            new WeightRenaming(source_patterns : @"^paligemma_with_expert.gemma_expert.model", target_patterns : "model.dit"),
                            // Weight on the hub have only `lm_head` saved, but PI0 doesn't create any lm-head initialized!
                            new WeightRenaming(
                                source_patterns : @"^paligemma_with_expert.gemma_expert.lm_head",
                                target_patterns : "model.dit.embed_tokens"
                            ),
                            new WeightRenaming(
                                source_patterns : @"^paligemma_with_expert.paligemma.lm_head",
                                target_patterns : "model.vlm.language_model.embed_tokens"
                            )
                } },
                { "esm", new List<WeightTransform>(){
                            new WeightRenaming(
                                "encoder.layer.*.attention.this.rotary_embeddings.inv_freq",
                                "rotary_embeddings.inv_freq"
                            )
                } },
                {"dinov3_convnext", new List<WeightTransform>(){ new WeightRenaming(@"(?<!model\.)stages", @"model.stages") } },
                {"dinov3_vit", new List<WeightTransform>(){ new WeightRenaming(@"(?<!model\.)layer.", @"model.layer.") } },
                { "timesfm2_5", new List<WeightTransform>(){
                            new WeightRenaming("ff0", "fc1"),
                            new WeightRenaming("ff1", "fc2")
                } },
                { "olmo_hybrid", new List<WeightTransform>(){
                            new WeightRenaming("attention_layer_norm", "input_layernorm"),
                            new WeightRenaming("feedforward_layer_norm", "post_attention_layernorm"),
                            new WeightConverter(
                                source_patterns : [
                                    "linear_attn.q_conv1d.weight",
                                    "linear_attn.k_conv1d.weight",
                                    "linear_attn.v_conv1d.weight"
                                ],
                                target_patterns : ["linear_attn.conv1d.weight"],
                                operations : [new Concatenate(dim :0)]
                            )
                } },
                { "qwen3_5_text", new List<WeightTransform>(){ new PrefixChange(prefix_to_remove : "language_model", model_prefix : "model") } },
                { "sam3_tracker", new List<WeightTransform>(){
                            new WeightRenaming(
                                source_patterns : @"detector_model.vision_encoder.backbone.", target_patterns : "vision_encoder.backbone."
                            ),
                            new WeightRenaming(source_patterns : @"tracker_neck.", target_patterns : "vision_encoder.neck."),
                            // the regex allows to remove the prefix, and add it back in revert mode
                            new WeightRenaming(source_patterns : @"tracker_model.(.+)", target_patterns : @"\1")
                } },
                { "t5gemma2_encoder", new List<WeightTransform>(){
                            new WeightRenaming(@"(?<!decoder\.)(?<!text_model\.)embed_tokens\.", "text_model.embed_tokens."),
                            new WeightRenaming(@"(?<!decoder\.)(?<!text_model\.)(?<!layer)(?<!_)norm\.", "text_model.norm."),
                            new WeightRenaming(@"(?<!vision_model.encoder\.)(?<!decoder\.)(?<!text_model\.)layers.", "text_model.layers.")
                } },
                { "mixtral", new List<WeightTransform>(){
                            new WeightRenaming(".block_sparse_moe.", ".mlp."),
                            new WeightConverter(
                                source_patterns : [
                                    ".experts.*.w1.weight",
                                    ".experts.*.w3.weight",
                                ],  // you give me a list of 2 keys, I collect a list of a list of tensors
                                target_patterns : [".experts.gate_up_proj"],  // target key gets the list of two tensors
                                operations : [
                                    new MergeModulelist(
                                        dim :0
                                    ),  // each process has two lists of tensors, we cat each list. -> we end up with 2 tensors
                                    new Concatenate(dim :1),  // each process has 2 tensors, gate and up, we concat them into gate_up
                                ]  // we want the loading to add this shard operation here. Though we can't shard after concats and merge, needs to be first
                            ),
                            new WeightConverter(
                                source_patterns : [
                                    ".experts.*.w2.weight",
                                ],
                                target_patterns : [".experts.down_proj"],  // target key gets the list of two tensors
                                operations : [
                                    new MergeModulelist(
                                        dim :0
                                    ),  // each process has two lists of tensors, we cat each list. -> we end up with 2 tensors
                                ]  // we want the loading to add this shard operation here. Though we can't shard after concats and merge, needs to be first
                            )
                } },
                { "qwen2_moe", new List<WeightTransform>(){
                            new WeightConverter(
                                source_patterns : [
                                    "mlp.experts.*.gate_proj.weight",
                                    "mlp.experts.*.up_proj.weight",
                                ],
                                target_patterns : ["mlp.experts.gate_up_proj"],
                                operations : [new MergeModulelist(dim :0), new Concatenate(dim :1)]
                            ),
                            new WeightConverter(
                                source_patterns : "mlp.experts.*.down_proj.weight",
                                target_patterns : "mlp.experts.down_proj",
                                operations : [new MergeModulelist(dim :0)]
                            )
                } },
                { "qwen3_vl_moe", new List<WeightTransform>(){
                            new WeightConverter(
                                source_patterns : "mlp.experts.gate_up_proj",
                                target_patterns : "mlp.experts.gate_up_proj",
                                operations : [ new Transpose(1, 2, check_dims : true)]
                            ),
                            new WeightConverter(
                                source_patterns : "mlp.experts.down_proj",
                                target_patterns : "mlp.experts.down_proj",
                                operations : [ new Transpose(1, 2, check_dims : true)]
                            )
                } },
                { "cosmos3_omni", new List<WeightTransform>(){
                            // Cosmos3 unified checkpoints store the Reasoner LLM with the old `model.` prefix
                            // stripped off and the ViT under flat `blocks.*` / `merger.*` / `patch_embed.*` /
                            // `pos_embed.*` / `deepstack_merger_list.*`. Re-target both to the nested Qwen3-VL
                            // layout (`model.language_model.*` and `model.visual.*`). Newer checkpoints also
                            // use Diffusers-style attention names; map them back to Qwen3-VL module names.
                            new WeightRenaming(
                                source_patterns : @"^(layers\.|embed_tokens\.|norm\.)",
                                target_patterns : @"model.language_model.\1"
                            ),
                            new WeightRenaming(
                                source_patterns : @"^(blocks\.|merger\.|patch_embed\.|pos_embed\.|deepstack_merger_list\.)",
                                target_patterns : @"model.visual.\1"
                            ),
                            new WeightRenaming(source_patterns : @"\.self_attn\.to_q\.", target_patterns : ".self_attn.q_proj."),
                            new WeightRenaming(source_patterns : @"\.self_attn\.to_k\.", target_patterns : ".self_attn.k_proj."),
                            new WeightRenaming(source_patterns : @"\.self_attn\.to_v\.", target_patterns : ".self_attn.v_proj."),
                            new WeightRenaming(source_patterns : @"\.self_attn\.to_out\.", target_patterns : ".self_attn.o_proj."),
                            new WeightRenaming(source_patterns : @"\.self_attn\.norm_q\.", target_patterns : ".self_attn.q_norm."),
                            new WeightRenaming(source_patterns : @"\.self_attn\.norm_k\.", target_patterns : ".self_attn.k_norm.")
                } },
                { "phimoe", new List<WeightTransform>(){
                            new WeightRenaming(".block_sparse_moe.", ".mlp."),
                            new WeightRenaming(".gate.weight", ".router.weight"),
                            new WeightConverter(
                                source_patterns : [
                                    ".experts.*.w1.weight",
                                    ".experts.*.w3.weight"
                                ],
                                target_patterns : [".experts.gate_up_proj"],
                                operations : [new MergeModulelist(dim :0), new Concatenate(dim :1)]
                            ),
                            new WeightConverter(
                                source_patterns : ".experts.*.w2.weight",
                                target_patterns : ".experts.down_proj",
                                operations : [new MergeModulelist(dim :0)]
                            )
                } },
                { "lfm2_moe", new List<WeightTransform>(){
                            new WeightConverter(
                                source_patterns : [
                                    "feed_forward.experts.*.w1.weight",
                                    "feed_forward.experts.*.w3.weight"
                                ],
                                target_patterns : ["feed_forward.experts.gate_up_proj"],
                                operations : [new MergeModulelist(dim :0), new Concatenate(dim :1)]
                            ),
                            new WeightConverter(
                                source_patterns : "feed_forward.experts.*.w2.weight",
                                target_patterns : "feed_forward.experts.down_proj",
                                operations : [new MergeModulelist(dim :0)]
                            )
                } },
                { "ernie4_5_vl_moe", new List<WeightTransform>(){
                            // vision
                            new WeightRenaming("vision_model", "vision_tower"),
                            // resampler
                            new WeightRenaming("spatial_linear.0", "spatial_linear.fc1"),
                            new WeightRenaming("spatial_linear.2", "spatial_linear.fc2"),
                            new WeightRenaming("spatial_linear.3", "spatial_linear.ln"),
                            new WeightRenaming("temporal_linear.0", "temporal_linear.fc1"),
                            new WeightRenaming("temporal_linear.2", "temporal_linear.fc2"),
                            new WeightRenaming("temporal_linear.3", "temporal_linear.ln"),
                            // language model
                            new WeightRenaming(@"(?<!language_model\.)embed_tokens", "language_model.embed_tokens"),
                            new WeightRenaming(@"(?<!language_model\.)layers", "language_model.layers"),
                            new WeightRenaming(@"(?<!_)(?<!\w)norm\.", "language_model.norm."),
                            new WeightConverter(
                                source_patterns : "mlp.gate.weight_1",
                                target_patterns : "mlp.vision_moe.gate.weight",
                                operations : [ new Transpose(dim0 : 0, dim1 : 1)]
                            ),
                            new WeightConverter(
                                source_patterns : "mlp.gate.weight",
                                target_patterns : "mlp.text_moe.gate.weight",
                                operations : [ new Transpose(dim0 : 0, dim1 : 1)]
                            ),
                            new WeightConverter(
                                source_patterns : ["mlp.moe_statics.e_score_correction_bias"],
                                target_patterns : [
                                    "mlp.text_moe.gate.moe_statics.e_score_correction_bias",
                                    "mlp.vision_moe.gate.moe_statics.e_score_correction_bias"
                                ],
                                operations : [new Chunk(dim : 0)]
                            ),
                            new WeightConverter(
                                source_patterns : ["experts.*.down_proj.weight"],
                                target_patterns : [
                                    "text_moe.experts.down_proj",
                                    "vision_moe.experts.down_proj",
                                ],
                                operations : [new ErnieFuseAndSplitTextVisionExperts(stack_dim : 0, concat_dim : 1)]
                            ),
                            new WeightConverter(
                                source_patterns : [
                                    "experts.*.gate_proj.weight",
                                    "experts.*.up_proj.weight",
                                ],
                                target_patterns : [
                                    "text_moe.experts.gate_up_proj",
                                    "vision_moe.experts.gate_up_proj",
                                ],
                                operations : [new ErnieFuseAndSplitTextVisionExperts(stack_dim : 0, concat_dim : 1)]
                            )
                } },
                // MaskFormer embeds both a Swin backbone (model_type="swin") and a DETR decoder
                // (model_type="detr") as submodules. Both get their mappings collected automatically, but
                // the Swin reverse mapping "mlp.fc1 → intermediate.dense" would corrupt DETR decoder keys
                // if it runs before the DETR reverse "layers.N.mlp.fc1 → layers.N.fc1".
                // By adding a "maskformer"-level mapping with the DETR fc1 rename, it is collected first
                // (model-level before submodule-level), so its reverse runs first and removes "mlp.fc1"
                // from DETR decoder paths before the Swin reverse can match them.
                { "maskformer", new List<WeightTransform>(){
                            new WeightRenaming(@"layers.(\d+).fc1", @"layers.\1.mlp.fc1"),
                            new WeightRenaming(@"layers.(\d+).fc2", @"layers.\1.mlp.fc2")
                } },
                    { "DetrModel", new List<WeightTransform>(){
                            new WeightRenaming("backbone.conv_encoder", "backbone"),
                            new WeightRenaming("out_proj", "o_proj"),
                            new WeightRenaming(@"layers.(\d+).fc1", @"layers.\1.mlp.fc1"),
                            new WeightRenaming(@"layers.(\d+).fc2", @"layers.\1.mlp.fc2")
                    } },
                { "rt_detr", new List<WeightTransform>(){
                            new WeightRenaming("out_proj", "o_proj"),
                            new WeightRenaming(@"layers.(\d+).fc1", @"layers.\1.mlp.fc1"),
                            new WeightRenaming(@"layers.(\d+).fc2", @"layers.\1.mlp.fc2"),
                            new WeightRenaming(@"encoder.encoder.(\d+).layers", @"encoder.aifi.\1.layers")
                } },
                { "RfDetrModel", new List<WeightTransform>(){
                            // RfDetrConvEncoder — backbone checkpoint layout + projector stages
                            new WeightRenaming(@"backbone.0.encoder.encoder", @"backbone.backbone"),
                            new WeightRenaming(@"backbone.0.projector", @"backbone.projector"),
                            new WeightRenaming(@"projector.stages.0.0.cv1.conv", @"projector.projector_layer.conv1.conv"),
                            new WeightRenaming(@"projector.stages.0.0.cv1.bn", @"projector.projector_layer.conv1.norm"),
                            new WeightRenaming(@"projector.stages.0.0.cv2.conv", @"projector.projector_layer.conv2.conv"),
                            new WeightRenaming(@"projector.stages.0.0.cv2.bn", @"projector.projector_layer.conv2.norm"),
                            new WeightRenaming(@"projector.stages.0.1", @"projector.layer_norm"),
                            new WeightRenaming(
                                @"projector.stages.0.0.m.(\d+).cv1.conv", @"projector.projector_layer.bottlenecks.\1.conv1.conv"
                            ),
                            new WeightRenaming(
                                @"projector.stages.0.0.m.(\d+).cv1.bn", @"projector.projector_layer.bottlenecks.\1.conv1.norm"
                            ),
                            new WeightRenaming(
                                @"projector.stages.0.0.m.(\d+).cv2.conv", @"projector.projector_layer.bottlenecks.\1.conv2.conv"
                            ),
                            new WeightRenaming(
                                @"projector.stages.0.0.m.(\d+).cv2.bn", @"projector.projector_layer.bottlenecks.\1.conv2.norm"
                            ),
                            // RfDetrDecoder
                            new WeightRenaming(@"transformer.decoder", @"decoder"),
                            new WeightRenaming(@"decoder.layers.(\d+).norm1", @"decoder.layers.\1.self_attn_layer_norm"),
                            new WeightRenaming(@"decoder.layers.(\d+).norm2", @"decoder.layers.\1.cross_attn_layer_norm"),
                            new WeightRenaming(@"decoder.layers.(\d+).linear1", @"decoder.layers.\1.mlp.fc1"),
                            new WeightRenaming(@"decoder.layers.(\d+).linear2", @"decoder.layers.\1.mlp.fc2"),
                            new WeightRenaming(@"decoder.layers.(\d+).norm3", @"decoder.layers.\1.layer_norm"),
                            new WeightRenaming(@"decoder.norm", @"decoder.layernorm"),
                            new WeightRenaming(@"^transformer\.enc_output_norm", @"enc_output_norm"),
                            new WeightRenaming(@"^transformer\.enc_output", @"enc_output"),
                            new WeightRenaming(@"transformer.enc_out_class_embed", @"enc_out_class_embed"),
                            new WeightRenaming(@"transformer.enc_out_bbox_embed", @"enc_out_bbox_embed"),
                            new WeightRenaming(@"refpoint_embed\.weight", @"reference_point_embed.weight"),
                            // RfDetrAttention
                            new WeightRenaming(@"self_attn.out_proj", @"self_attn.o_proj"),
                            new WeightConverter(
                                source_patterns : [@"self_attn.in_proj_bias"],
                                target_patterns : [@"self_attn.q_proj.bias", @"self_attn.k_proj.bias", @"self_attn.v_proj.bias"],
                                operations : [new Chunk(dim : 0)]
                            ),
                            new WeightConverter(
                                source_patterns : [@"self_attn.in_proj_weight"],
                                target_patterns : [@"self_attn.q_proj.weight", @"self_attn.k_proj.weight", @"self_attn.v_proj.weight"],
                                operations : [new Chunk(dim : 0)]
                            )
                } },
                { "RfDetrForObjectDetection", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : "^", target_patterns : "model.")
                } },
                { "RfDetrForInstanceSegmentation", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : "^(?!segmentation_head)", target_patterns : "model."),
                            new WeightRenaming(@"segmentation_head\.query_features_block\.layers\.0", @"query_features_block.mlp.fc1"),
                            new WeightRenaming(@"segmentation_head\.query_features_block\.layers\.2", @"query_features_block.mlp.fc2"),
                            new WeightRenaming(@"segmentation_head\.query_features_block\.norm_in", @"query_features_block.norm"),
                            new WeightRenaming(@"segmentation_head\.blocks\.(\d+)\.norm", @"blocks.\1.layernorm"),
                            new WeightRenaming(@"segmentation_head\.blocks\.(\d+)\.dwconv", @"blocks.\1.depthwise_conv"),
                            new WeightRenaming(@"segmentation_head\.blocks\.(\d+)\.pwconv1", @"blocks.\1.pointwise_conv"),
                            new WeightRenaming(@"segmentation_head\.spatial_features_proj", @"spatial_features_proj"),
                            new WeightRenaming(@"segmentation_head\.query_features_proj", @"query_features_proj"),
                            new WeightRenaming(@"segmentation_head\.bias", @"segmentation_bias")
                } },
                { "ConditionalDetrModel", new List<WeightTransform>(){
                            new WeightRenaming("backbone.conv_encoder", "backbone"),
                            new WeightRenaming("self_attn.out_proj", "self_attn.o_proj"),
                            new WeightRenaming("encoder_attn.out_proj", "encoder_attn.o_proj"),
                            new WeightRenaming(@"layers.(\d+).fc1", @"layers.\1.mlp.fc1"),
                            new WeightRenaming(@"layers.(\d+).fc2", @"layers.\1.mlp.fc2"),
                            // Decoder this-attention projections moved into self_attn module
                            new WeightRenaming(@"decoder.layers.(\d+).sa_qcontent_proj", @"decoder.layers.\1.self_attn.q_content_proj"),
                            new WeightRenaming(@"decoder.layers.(\d+).sa_qpos_proj", @"decoder.layers.\1.self_attn.q_pos_proj"),
                            new WeightRenaming(@"decoder.layers.(\d+).sa_kcontent_proj", @"decoder.layers.\1.self_attn.k_content_proj"),
                            new WeightRenaming(@"decoder.layers.(\d+).sa_kpos_proj", @"decoder.layers.\1.self_attn.k_pos_proj"),
                            new WeightRenaming(@"decoder.layers.(\d+).sa_v_proj", @"decoder.layers.\1.self_attn.v_proj"),
                            // Decoder cross-attention projections moved into encoder_attn module
                            new WeightRenaming(@"decoder.layers.(\d+).ca_qcontent_proj", @"decoder.layers.\1.encoder_attn.q_content_proj"),
                            new WeightRenaming(@"decoder.layers.(\d+).ca_qpos_proj", @"decoder.layers.\1.encoder_attn.q_pos_proj"),
                            new WeightRenaming(@"decoder.layers.(\d+).ca_kcontent_proj", @"decoder.layers.\1.encoder_attn.k_content_proj"),
                            new WeightRenaming(@"decoder.layers.(\d+).ca_kpos_proj", @"decoder.layers.\1.encoder_attn.k_pos_proj"),
                            new WeightRenaming(@"decoder.layers.(\d+).ca_v_proj", @"decoder.layers.\1.encoder_attn.v_proj"),
                            new WeightRenaming(
                                @"decoder.layers.(\d+).ca_qpos_sine_proj", @"decoder.layers.\1.encoder_attn.q_pos_sine_proj"
                            )
                } },
                { "deformable_detr", new List<WeightTransform>(){
                            new WeightRenaming("backbone.conv_encoder", "backbone"),
                            new WeightRenaming("self_attn.out_proj", "self_attn.o_proj"),
                            new WeightRenaming(@"layers.(\d+).fc1", @"layers.\1.mlp.fc1"),
                            new WeightRenaming(@"layers.(\d+).fc2", @"layers.\1.mlp.fc2")
                } },
                { "d_fine", new List<WeightTransform>(){
                            new WeightRenaming("out_proj", "o_proj"),
                            new WeightRenaming(@"layers.(\d+).fc1", @"layers.\1.mlp.layers.0"),
                            new WeightRenaming(@"layers.(\d+).fc2", @"layers.\1.mlp.layers.1"),
                            new WeightRenaming(@"encoder.encoder.(\d+).layers", @"encoder.aifi.\1.layers")
                } },
                { "nemotron_h", new List<WeightTransform>(){
                            new WeightRenaming("backbone.", "model."),
                            new WeightConverter(
                                source_patterns : [
                                    "mixer.experts.*.up_proj.weight"
                                ],
                                target_patterns : ["mixer.experts.up_proj"],
                                operations : [new MergeModulelist(dim :0)]
                            ),
                            new WeightConverter(
                                source_patterns : [
                                    "mixer.experts.*.down_proj.weight",
                                ],
                                target_patterns : ["mixer.experts.down_proj"],
                                operations : [new MergeModulelist(dim :0)]
                            )
                } },
                { "jamba", new List<WeightTransform>(){
                            new WeightConverter(
                                source_patterns : [
                                    "feed_forward.experts.*.gate_proj.weight",
                                    "feed_forward.experts.*.up_proj.weight",
                                ],
                                target_patterns : ["feed_forward.experts.gate_up_proj"],
                                operations : [new MergeModulelist(dim :0), new Concatenate(dim :1)]
                            ),
                            new WeightConverter(
                                source_patterns : "feed_forward.experts.*.down_proj.weight",
                                target_patterns : "feed_forward.experts.down_proj",
                                operations : [new MergeModulelist(dim :0)]
                            )
                } },
                { "nomic_bert", new List<WeightTransform>(){
                            new WeightRenaming(@"encoder.layers", @"layers"),
                            new WeightRenaming(@"emb_ln", @"embeddings.LayerNorm"),
                            new WeightRenaming(@"attn.out_proj", @"self_attn.o_proj"),
                            new WeightRenaming(@"fc11", @"up_proj"),
                            new WeightRenaming(@"fc12", @"gate_proj"),
                            new WeightRenaming(@"fc2", @"down_proj"),
                            new WeightRenaming(@"norm1", @"post_attention_layernorm"),
                            new WeightRenaming(
                                @"norm2",
                                @"post_mlp_layernorm"
                            ),
                            new WeightConverter(
                                source_patterns : ["attn.Wqkv"],
                                target_patterns : [
                                    "self_attn.q_proj",
                                    "self_attn.k_proj",
                                    "self_attn.v_proj",
                                ],
                                operations : [new Chunk(dim : 0)]
                            )
                } },
                { "jina_embeddings_v3", new List<WeightTransform>(){
                            new WeightRenaming(source_patterns : "emb_ln", target_patterns : "embeddings.LayerNorm"),
                            new WeightRenaming(source_patterns : "encoder.layers", target_patterns : "layers"),
                            new WeightRenaming(source_patterns : "mixer.out_proj", target_patterns : "self_attn.o_proj"),
                            new WeightRenaming(source_patterns : "norm1", target_patterns : "post_attention_layernorm"),
                            new WeightRenaming(source_patterns : "norm2", target_patterns : "post_mlp_layernorm"),
                            new WeightConverter(
                                source_patterns : ["mixer.Wqkv"],
                                target_patterns : [
                                    "self_attn.q_proj",
                                    "self_attn.k_proj",
                                    "self_attn.v_proj"
                                ],
                                operations : [new Chunk(dim : 0)]
                            )
                } },
                { "cohere_asr", new List<WeightTransform>(){
                            new WeightRenaming(@"encoder\.pre_encode\.conv\.", @"encoder.subsampling.layers."),
                            new WeightRenaming(@"encoder\.pre_encode\.out\.", @"encoder.subsampling.linear."),
                            new WeightRenaming(@"transf_decoder\._embedding\.position_embedding\.pos_enc", @"decoder.pos_emb.weight"),
                            new WeightRenaming(@"transf_decoder\._embedding\.token_embedding", @"decoder.embed_tokens"),
                            new WeightRenaming(@"transf_decoder\._embedding\.layer_norm", @"decoder.embedding_layernorm"),
                            new WeightRenaming(@"transf_decoder\._decoder\.final_layer_norm", @"decoder.norm"),
                            new WeightRenaming(@"transf_decoder\._decoder\.layers", @"decoder.layers"),
                            new WeightRenaming(@"encoder_decoder_proj\.", @"decoder.proj."),
                            new WeightRenaming(@"encoder\.(.+)\.self_attn\.linear_q", @"encoder.\1.self_attn.q_proj"),
                            new WeightRenaming(@"encoder\.(.+)\.self_attn\.linear_k", @"encoder.\1.self_attn.k_proj"),
                            new WeightRenaming(@"encoder\.(.+)\.self_attn\.linear_v", @"encoder.\1.self_attn.v_proj"),
                            new WeightRenaming(@"encoder\.(.+)\.self_attn\.linear_out", @"encoder.\1.self_attn.o_proj"),
                            new WeightRenaming(@"encoder\.(.+)\.self_attn\.linear_pos", @"encoder.\1.self_attn.relative_k_proj"),
                            new WeightRenaming(@"encoder\.(.+)\.self_attn\.pos_bias_u", @"encoder.\1.self_attn.bias_u"),
                            new WeightRenaming(@"encoder\.(.+)\.self_attn\.pos_bias_v", @"encoder.\1.self_attn.bias_v"),
                            new WeightRenaming(@"decoder\.(.+)\.first_sub_layer\.query_net", @"decoder.\1.self_attn.q_proj"),
                            new WeightRenaming(@"decoder\.(.+)\.first_sub_layer\.key_net", @"decoder.\1.self_attn.k_proj"),
                            new WeightRenaming(@"decoder\.(.+)\.first_sub_layer\.value_net", @"decoder.\1.self_attn.v_proj"),
                            new WeightRenaming(@"decoder\.(.+)\.first_sub_layer\.out_projection", @"decoder.\1.self_attn.o_proj"),
                            new WeightRenaming(@"\.second_sub_layer\.query_net", @".encoder_attn.q_proj"),
                            new WeightRenaming(@"\.second_sub_layer\.key_net", @".encoder_attn.k_proj"),
                            new WeightRenaming(@"\.second_sub_layer\.value_net", @".encoder_attn.v_proj"),
                            new WeightRenaming(@"\.second_sub_layer\.out_projection", @".encoder_attn.o_proj"),
                            new WeightRenaming(@"\.third_sub_layer\.dense_in", @".mlp.fc1"),
                            new WeightRenaming(@"\.third_sub_layer\.dense_out", @".mlp.fc2"),
                            new WeightRenaming(@"\.layer_norm_1\.", @".input_layernorm."),
                            new WeightRenaming(@"\.layer_norm_2\.", @".post_attention_layernorm."),
                            new WeightRenaming(@"\.layer_norm_3\.", @".final_layernorm."),
                            new WeightRenaming(@"\.conv\.batch_norm", @".conv.norm"),
                            new WeightRenaming(@"log_softmax\.mlp\.layer0", @"proj_out")
                } },
                { "qianfan_ocr", new List<WeightTransform>(){
                            new WeightRenaming(@"^vision_model\.", @"model\.vision_tower\."),
                            new WeightRenaming(@"encoder\.layers\.", @"layers\."),
                            new WeightRenaming(@"\.ls1", @"\.lambda_1"),
                            new WeightRenaming(@"\.ls2", @"\.lambda_2"),
                            new WeightRenaming(@"(layers\.\d+)\.attn\.proj\.", @"\1.attention.projection_layer."),
                            new WeightRenaming(@"\.norm1\.", @"\.layernorm_before\."),
                            new WeightRenaming(@"\.norm2\.", @"\.layernorm_after\."),
                            new WeightRenaming(@"\.embeddings\.class_embedding", @"\.embeddings\.cls_token"),
                            new WeightRenaming(@"\.embeddings\.position_embedding", @"\.embeddings\.position_embeddings"),
                            new WeightRenaming(@"\.embeddings\.patch_embedding\.", @"\.embeddings\.patch_embeddings\.projection\."),
                            new WeightRenaming(@"^language_model\.model\.", @"model\.language_model\."),
                            new WeightRenaming(@"^language_model\.lm_head\.", @"lm_head\."),
                            new WeightRenaming(@"^mlp1\.0\.", @"model\.multi_modal_projector\.layer_norm\."),
                            new WeightRenaming(@"^mlp1\.1\.", @"model\.multi_modal_projector\.linear_1\."),
                            new WeightRenaming(@"^mlp1\.3\.", @"model\.multi_modal_projector\.linear_2\."),
                            new WeightConverter(
                                source_patterns : ["attn.qkv.weight"],
                                target_patterns : ["attention.q_proj.weight", "attention.k_proj.weight", "attention.v_proj.weight"],
                                operations : [new Chunk(dim : 0)]
                            ),
                            new WeightConverter(
                                source_patterns : ["attn.qkv.bias"],
                                target_patterns : ["attention.q_proj.bias", "attention.k_proj.bias", "attention.v_proj.bias"],
                                operations : [new Chunk(dim : 0)]
                            )
                } },
                { "legacy", new List<WeightTransform>(){
                            new WeightRenaming(
                                source_patterns : "LayerNorm.gamma",
                                target_patterns : "LayerNorm.weight"
                            ),
                            new WeightRenaming(
                                source_patterns : "LayerNorm.beta",
                                target_patterns : "LayerNorm.bias"
                            )
                } },
                { "sapiens2", new List<WeightTransform>(){
                            new WeightRenaming(@"^cls_token$", @"embeddings.cls_token"),
                            new WeightRenaming(@"^storage_tokens$", @"embeddings.register_tokens"),
                            new WeightRenaming(@"^patch_embed\.projection\.", @"embeddings.patch_embeddings."),
                            new WeightRenaming(@"blocks\.(\d+)\.", @"model.layer.\1."),
                            new WeightRenaming(@"attn\.proj\.", @"attention.o_proj."),
                            new WeightRenaming(@"attn\.wq\.", @"attention.q_proj."),
                            new WeightRenaming(@"attn\.wk\.", @"attention.k_proj."),
                            new WeightRenaming(@"attn\.wv\.", @"attention.v_proj."),
                            new WeightRenaming(@"attn\.q_norm\.", @"attention.q_norm."),
                            new WeightRenaming(@"attn\.k_norm\.", @"attention.k_norm."),
                            new WeightRenaming(@"attn\.gamma\.weight$", @"layer_scale1.lambda1"),
                            new WeightRenaming(@"ffn\.w3\.", @"mlp.down_proj."),
                            new WeightRenaming(@"\.ln1\.", @".norm1."),
                            new WeightRenaming(@"\.ln2\.", @".norm2."),
                            new WeightRenaming(@"^ln1\.", @"norm."),
                            new WeightConverter(
                                source_patterns : [@"ffn\.w12\.weight"],
                                target_patterns : [@"mlp.gate_proj.weight", @"mlp.up_proj.weight"],
                                operations : [new Chunk(dim : 0)]
                            ),
                            new WeightConverter(
                                source_patterns : [@"ffn\.w12\.bias"],
                                target_patterns : [@"mlp.gate_proj.bias", @"mlp.up_proj.bias"],
                                operations : [new Chunk(dim : 0)]
                            )
                } },
                { "Sapiens2ForSemanticSegmentation", new List<WeightTransform>(){
                            new WeightRenaming(@"^backbone\.", @"model."),
                            new WeightRenaming(
                                @"decode_head\.deconv_layers\.0\.weight", @"decode_head.upsample_layers.0.convolution.weight"
                            ),
                            new WeightRenaming(
                                @"decode_head\.deconv_layers\.3\.weight", @"decode_head.upsample_layers.1.convolution.weight"
                            ),
                            new WeightRenaming(
                                @"decode_head\.deconv_layers\.6\.weight", @"decode_head.upsample_layers.2.convolution.weight"
                            ),
                            new WeightRenaming(
                                @"decode_head\.deconv_layers\.9\.weight", @"decode_head.upsample_layers.3.convolution.weight"
                            ),
                            new WeightRenaming(@"decode_head\.conv_layers\.0\.(weight|bias)", @"decode_head.conv_layers.0.convolution.\1"),
                            new WeightRenaming(@"decode_head\.conv_layers\.3\.(weight|bias)", @"decode_head.conv_layers.1.convolution.\1"),
                            new WeightRenaming(@"decode_head\.conv_seg\.", @"decode_head.predictor.")
                } },
                { "Sapiens2ForPoseEstimation", new List<WeightTransform>(){
                            new WeightRenaming(@"^backbone\.", @"model."),
                            new WeightRenaming(
                                @"decode_head\.deconv_layers\.0\.weight", @"decode_head.upsample_layers.0.convolution.weight"
                            ),
                            new WeightRenaming(
                                @"decode_head\.deconv_layers\.3\.weight", @"decode_head.upsample_layers.1.convolution.weight"
                            ),
                            new WeightRenaming(@"decode_head\.conv_layers\.0\.(weight|bias)", @"decode_head.conv_layers.0.convolution.\1"),
                            new WeightRenaming(@"decode_head\.conv_layers\.3\.(weight|bias)", @"decode_head.conv_layers.1.convolution.\1"),
                            new WeightRenaming(@"decode_head\.conv_layers\.6\.(weight|bias)", @"decode_head.conv_layers.2.convolution.\1"),
                            new WeightRenaming(@"decode_head\.conv_pose\.", @"decode_head.predictor.")
                } },
                { "Sapiens2ForNormalEstimation", new List<WeightTransform>(){
                            new WeightRenaming(@"^backbone\.", @"model."),
                            new WeightRenaming(
                                @"decode_head\.input_conv\.0\.(weight|bias)",
                                @"decode_head.input_conv.convolution.\1"
                            ),
                            new WeightRenaming(
                                @"decode_head\.upsample_blocks\.(\d+)\.0\.weight",
                                @"decode_head.upsample_layers.\1.convolution.weight"
                            ),
                            new WeightRenaming(
                                @"decode_head\.upsample_blocks\.(\d+)\.0\.bias",
                                @"decode_head.upsample_layers.\1.convolution.bias"
                            ),
                            new WeightRenaming(
                                @"decode_head\.conv_layers\.0\.(weight|bias)",
                                @"decode_head.conv_layers.0.convolution.\1"
                            ),
                            new WeightRenaming(
                                @"decode_head\.conv_layers\.3\.(weight|bias)",
                                @"decode_head.conv_layers.1.convolution.\1"
                            ),
                            new WeightRenaming(
                                @"decode_head\.conv_layers\.6\.(weight|bias)",
                                @"decode_head.conv_layers.2.convolution.\1"
                            ),
                            new WeightRenaming(@"decode_head\.conv_normal\.", @"decode_head.predictor.")
                } },
                { "Sapiens2ForPointmapEstimation", new List<WeightTransform>(){
                            new WeightRenaming(@"^backbone\.", @"model."),
                            new WeightRenaming(
                                @"decode_head\.input_conv\.0\.(weight|bias)",
                                @"decode_head.input_conv.convolution.\1"
                            ),
                            new WeightRenaming(
                                @"decode_head\.upsample_blocks\.(\d+)\.0\.weight",
                                @"decode_head.upsample_layers.\1.convolution.weight"
                            ),
                            new WeightRenaming(
                                @"decode_head\.upsample_blocks\.(\d+)\.0\.bias",
                                @"decode_head.upsample_layers.\1.convolution.bias"
                            ),
                            new WeightRenaming(
                                @"decode_head\.conv_layers\.0\.(weight|bias)",
                                @"decode_head.conv_layers.0.convolution.\1"
                            ),
                            new WeightRenaming(
                                @"decode_head\.conv_layers\.3\.(weight|bias)",
                                @"decode_head.conv_layers.1.convolution.\1"
                            ),
                            new WeightRenaming(
                                @"decode_head\.conv_layers\.6\.(weight|bias)",
                                @"decode_head.conv_layers.2.convolution.\1"
                            ),
                            new WeightRenaming(@"decode_head\.conv_pointmap\.", @"decode_head.predictor."),
                            new WeightRenaming(
                                @"decode_head\.scale_conv_layers\.0\.weight",
                                @"scale_head.conv_layers.0.convolution.weight"
                            ),
                            new WeightRenaming(
                                @"decode_head\.scale_conv_layers\.0\.bias",
                                @"scale_head.conv_layers.0.convolution.bias"
                            ),
                            new WeightRenaming(
                                @"decode_head\.scale_conv_layers\.3\.weight",
                                @"scale_head.conv_layers.1.convolution.weight"
                            ),
                            new WeightRenaming(
                                @"decode_head\.scale_conv_layers\.3\.bias",
                                @"scale_head.conv_layers.1.convolution.bias"
                            ),
                            new WeightRenaming(
                                @"decode_head\.scale_conv_layers\.6\.weight",
                                @"scale_head.conv_layers.2.convolution.weight"
                            ),
                            new WeightRenaming(
                                @"decode_head\.scale_conv_layers\.6\.bias",
                                @"scale_head.conv_layers.2.convolution.bias"
                            ),
                            new WeightRenaming(@"decode_head\.scale_final_layer\.1\.", @"scale_head.predictor.block1.layers.0."),
                            new WeightRenaming(@"decode_head\.scale_final_layer\.3\.", @"scale_head.predictor.block2.layers.0."),
                            new WeightRenaming(@"decode_head\.scale_final_layer\.5\.", @"scale_head.predictor.proj.")
                } },
                { "Sapiens2ForImageMatting", new List<WeightTransform>(){
                            new WeightRenaming(@"^backbone\.", @"model."),
                            new WeightRenaming(
                                @"decode_head\.input_conv\.0\.(weight|bias)",
                                @"decode_head.input_conv.convolution.\1"
                            ),
                            new WeightRenaming(
                                @"decode_head\.upsample_blocks\.(\d+)\.0\.weight",
                                @"decode_head.upsample_layers.\1.convolution.weight"
                            ),
                            new WeightRenaming(
                                @"decode_head\.upsample_blocks\.(\d+)\.0\.bias",
                                @"decode_head.upsample_layers.\1.convolution.bias"
                            ),
                            new WeightRenaming(
                                @"decode_head\.conv_layers\.0\.(weight|bias)",
                                @"decode_head.conv_layers.0.convolution.\1"
                            ),
                            new WeightRenaming(
                                @"decode_head\.conv_layers\.3\.(weight|bias)",
                                @"decode_head.conv_layers.1.convolution.\1"
                            ),
                            new WeightRenaming(
                                @"decode_head\.conv_layers\.6\.(weight|bias)",
                                @"decode_head.conv_layers.2.convolution.\1"
                            ),
                            new WeightRenaming(@"decode_head\.conv_matting\.", @"decode_head.predictor.")
                } },
                { "tipsv2", new List<WeightTransform>(){
                            new WeightRenaming("text_encoder", "text_model"),
                            new WeightRenaming("vision_encoder", "vision_model")
                } },
                { "Tipsv2TextModel", new List<WeightTransform>(){
                            new PrefixChange(prefix_to_remove : "text_encoder"),
                            new WeightRenaming(@"ln_final\.", "final_layer_norm."),
                            new WeightRenaming(@"token_embedding\.", "embeddings.token_embedding."),
                            new WeightRenaming(@"transformer\.resblocks\.", @"encoder.layers."),
                            new WeightRenaming(@"\.ln_1\.", ".layer_norm1."),
                            new WeightRenaming(@"\.ln_2\.", ".layer_norm2."),
                            new WeightRenaming(@"\.attn\.", ".self_attn."),
                            new WeightRenaming(@"\.mlp\.c_fc\.", ".mlp.fc1."),
                            new WeightRenaming(@"\.mlp\.c_proj\.", ".mlp.fc2."),
                            new WeightConverter(
                                source_patterns : [@"\.in_proj_weight"],
                                target_patterns : [".q_proj.weight", ".k_proj.weight", ".v_proj.weight"],
                                operations : [new Chunk(dim : 0)]
                            ),
                            new WeightConverter(
                                source_patterns : [@"\.in_proj_bias"],
                                target_patterns : [".q_proj.bias", ".k_proj.bias", ".v_proj.bias"],
                                operations : [new Chunk(dim : 0)]
                            )
                } },
                { "Tipsv2VisionModel", new List<WeightTransform>(){
                            new PrefixChange(prefix_to_remove : "vision_encoder"),
                            new WeightRenaming(@"patch_embed\.proj\.", "embeddings.patch_embeddings.projection."),
                            new WeightRenaming(@"cls_token", "embeddings.cls_token"),
                            new WeightRenaming(@"mask_token", "embeddings.mask_token"),
                            new WeightRenaming(@"register_tokens", "embeddings.register_tokens"),
                            new WeightRenaming(@"pos_embed", "embeddings.position_embeddings"),
                            new WeightRenaming(@"norm\.", "layernorm."),
                            new WeightRenaming(@"blocks\.", @"encoder.layer."),
                            new WeightRenaming(@"\.attn\.proj\.", ".attention.output.dense."),
                            new WeightRenaming(@"\.ls1\.gamma", ".layer_scale1.lambda1"),
                            new WeightRenaming(@"\.ls2\.gamma", ".layer_scale2.lambda1"),
                            new WeightRenaming(@"\.mlp\.c_fc\.", ".mlp.fc1."),  // if config.use_swiglu_ffn=False
                            new WeightRenaming(@"\.mlp\.c_proj\.", ".mlp.fc2."),  // if config.use_swiglu_ffn=False
                            new WeightRenaming(@"\.mlp\.w12\.", ".mlp.weights_in."),  // if config.use_swiglu_ffn=True
                            new WeightRenaming(@"\.mlp\.w3\.", ".mlp.weights_out."),  // if config.use_swiglu_ffn=True
                            new WeightConverter(
                                source_patterns : [@"\.attn\.qkv\.weight"],
                                target_patterns : [
                                    ".attention.attention.query.weight",
                                    ".attention.attention.key.weight",
                                    ".attention.attention.value.weight"
                                ],
                                operations : [new Chunk(dim : 0)]
                            ),
                            new WeightConverter(
                                source_patterns : [@"\.attn\.qkv\.bias"],
                                target_patterns : [
                                    ".attention.attention.query.bias",
                                    ".attention.attention.key.bias",
                                    ".attention.attention.value.bias"
                                ],
                                operations : [new Chunk(dim : 0)]
                            )
                } },
                { "tipsv2_dpt", new List<WeightTransform>(){
                            new WeightRenaming("vision_encoder", "backbone"),
                            new WeightRenaming(
                                @"head\.reassemble\.readout_projects\.(\d+)",
                                @"neck.reassemble_stage.readout_projects.\1.layers.0"
                            ),
                            new WeightRenaming(
                                @"head\.reassemble\.out_projections\.(\d+)\.", @"neck.reassemble_stage.layers.\1.projection."
                            ),
                            new WeightRenaming(@"head\.reassemble\.resize_layers\.(\d+)\.", @"neck.reassemble_stage.layers.\1.resize."),
                            new WeightRenaming(@"head\.fusion_blocks\.(\d+)\.out_conv\.", @"neck.fusion_stage.layers.\1.projection."),
                            new WeightRenaming(
                                @"head\.fusion_blocks\.(\d+)\.main_unit\.conv1\.",
                                @"neck.fusion_stage.layers.\1.residual_layer2.convolution1."
                            ),
                            new WeightRenaming(
                                @"head\.fusion_blocks\.(\d+)\.main_unit\.conv2\.",
                                @"neck.fusion_stage.layers.\1.residual_layer2.convolution2."
                            ),
                            new WeightRenaming(
                                @"head\.fusion_blocks\.(\d+)\.residual_unit\.conv1\.",
                                @"neck.fusion_stage.layers.\1.residual_layer1.convolution1."
                            ),
                            new WeightRenaming(
                                @"head\.fusion_blocks\.(\d+)\.residual_unit\.conv2\.",
                                @"neck.fusion_stage.layers.\1.residual_layer1.convolution2."
                            ),
                            new WeightRenaming(@"head\.convs", "neck.convs"),
                            new WeightRenaming(@"head\.project", "decoder.project"),
                            new WeightRenaming(@"depth_head\.depth_head\.", "depth_decoder.head."),
                            new WeightRenaming(@"normals_head\.normals_head\.", "normals_decoder.head."),
                            new WeightRenaming(@"segmentation_head\.segmentation_head\.", "segmentation_decoder.head.")
                } },
                { "Tipsv2DptForDepthEstimation", new List<WeightTransform>(){
                            new WeightRenaming("vision_encoder", "backbone"),
                            new WeightRenaming(
                                @"depth_head\.reassemble\.readout_projects\.(\d+)",
                                @"neck.reassemble_stage.readout_projects.\1.layers.0"
                            ),
                            new WeightRenaming(
                                @"depth_head\.reassemble\.out_projections\.(\d+)\.", @"neck.reassemble_stage.layers.\1.projection."
                            ),
                            new WeightRenaming(
                                @"depth_head\.reassemble\.resize_layers\.(\d+)\.", @"neck.reassemble_stage.layers.\1.resize."
                            ),
                            new WeightRenaming(
                                @"depth_head\.fusion_blocks\.(\d+)\.out_conv\.", @"neck.fusion_stage.layers.\1.projection."
                            ),
                            new WeightRenaming(
                                @"depth_head\.fusion_blocks\.(\d+)\.main_unit\.conv1\.",
                                @"neck.fusion_stage.layers.\1.residual_layer2.convolution1."
                            ),
                            new WeightRenaming(
                                @"depth_head\.fusion_blocks\.(\d+)\.main_unit\.conv2\.",
                                @"neck.fusion_stage.layers.\1.residual_layer2.convolution2."
                            ),
                            new WeightRenaming(
                                @"depth_head\.fusion_blocks\.(\d+)\.residual_unit\.conv1\.",
                                @"neck.fusion_stage.layers.\1.residual_layer1.convolution1."
                            ),
                            new WeightRenaming(
                                @"depth_head\.fusion_blocks\.(\d+)\.residual_unit\.conv2\.",
                                @"neck.fusion_stage.layers.\1.residual_layer1.convolution2."
                            ),
                            new WeightRenaming(@"depth_head\.convs", "neck.convs"),
                            new WeightRenaming(@"depth_head\.project", "decoder.project"),
                            new WeightRenaming(@"depth_head\.depth_head\.", "decoder.head.")
                } }
            };

            mapping["Tipsv2DptForNormalEstimation"] = mapping["Tipsv2DptForDepthEstimation"].Select(renaming =>
                 new WeightRenaming(renaming.source_patterns[0].Replace("depth", "normals"), renaming.target_patterns[0])).ToList<WeightTransform>();

            mapping["Tipsv2DptForSemanticSegmentation"] = mapping["Tipsv2DptForDepthEstimation"].Select(renaming =>
                 new WeightRenaming(renaming.source_patterns[0].Replace("depth", "segmentation"), renaming.target_patterns[0])).ToList<WeightTransform>();

            // The legacy mapping is added to the esm model here since the extra weight renaming do not apply to the esm model.
            mapping["esm"].AddRange(clone(mapping["legacy"]));

            mapping["legacy"].AddRange([
                new WeightRenaming(
                    source_patterns:".weight_g$",
                    target_patterns:".parametrizations.weight.original0"
                ),
                new WeightRenaming(
                    source_patterns:".weight_v$",
                    target_patterns:".parametrizations.weight.original1"
                ),
            ]);

            // Base DetrModel/ConditionalDetrModel transforms are picked up automatically as
            // scoped sub-module transforms; only the segmentation-specific patterns are needed here.
            mapping["DetrForSegmentation"] = [
                new WeightRenaming("bbox_attention.q_linear", "bbox_attention.q_proj"),
                new WeightRenaming("bbox_attention.k_linear", "bbox_attention.k_proj"),
                new WeightRenaming("mask_head.lay1", "mask_head.conv1.conv"),
                new WeightRenaming("mask_head.gn1", "mask_head.conv1.norm"),
                new WeightRenaming("mask_head.lay2", "mask_head.conv2.conv"),
                new WeightRenaming("mask_head.gn2", "mask_head.conv2.norm"),
                new WeightRenaming("mask_head.adapter1", "mask_head.fpn_stages.0.fpn_adapter"),
                new WeightRenaming("mask_head.lay3", "mask_head.fpn_stages.0.refine.conv"),
                new WeightRenaming("mask_head.gn3", "mask_head.fpn_stages.0.refine.norm"),
                new WeightRenaming("mask_head.adapter2", "mask_head.fpn_stages.1.fpn_adapter"),
                new WeightRenaming("mask_head.lay4", "mask_head.fpn_stages.1.refine.conv"),
                new WeightRenaming("mask_head.gn4", "mask_head.fpn_stages.1.refine.norm"),
                new WeightRenaming("mask_head.adapter3", "mask_head.fpn_stages.2.fpn_adapter"),
                new WeightRenaming("mask_head.lay5", "mask_head.fpn_stages.2.refine.conv"),
                new WeightRenaming("mask_head.gn5", "mask_head.fpn_stages.2.refine.norm"),
                new WeightRenaming("mask_head.out_lay", "mask_head.output_conv"),
            ];

            mapping["ConditionalDetrForSegmentation"] = clone(mapping["DetrForSegmentation"]);

            mapping["kimi_k25"].AddRange(clone(mapping["qwen2_moe"]));

            mapping["ernie4_5_moe"] = clone(mapping["qwen2_moe"]);

            mapping["ernie4_5_moe"].AddRange([
                new WeightRenaming("mlp.moe_statics.e_score_correction_bias", "mlp.gate.moe_statics.e_score_correction_bias")
            ]);

            mapping["BeitModel"] = Enumerable.Concat(clone(mapping["ViTModel"]), [
                new WeightRenaming("encoder.relative_position_bias", "shared_position_bias"),
                new WeightRenaming(
                    "attention.attention.relative_position_bias.relative_position_bias_table",
                    "relative_position_bias.relative_position_bias_table"
                ),
            ]).ToList<WeightTransform>();

            mapping["pixio"] = clone(mapping["ViTModel"]);
            mapping["pixio"].AddRange([
                new WeightRenaming("norm1", "layernorm_before"),
                new WeightRenaming("norm2", "layernorm_after"),
                new WeightRenaming(@"^encoder\.", "pixio."),
            ]);

            mapping["minimax_m2"] = clone(mapping["mixtral"]);
            mapping["minimax_m2"].AddRange([
                new WeightRenaming(".block_sparse_moe.e_score_correction_bias", ".mlp.e_score_correction_bias"),
            ]);

            mapping["exaone_moe"] = clone(mapping["qwen2_moe"]);
            mapping["exaone_moe"].AddRange([new WeightRenaming("mlp.e_score_correction_bias", "mlp.gate.e_score_correction_bias")]);

            mapping["mimo_v2_flash"] = clone(mapping["qwen2_moe"]);
            mapping["mimo_v2_flash"].AddRange([
                new WeightRenaming("self_attn.attention_sink_bias", "self_attn.sinks"),
            ]);

            // HYV3: qwen2_moe expert fusion + attribute renames for MiniMaxM2-style inheritance
            mapping["hy_v3"] = clone(mapping["qwen2_moe"]);
            mapping["hy_v3"].AddRange([
                new WeightRenaming(source_patterns:@"mlp\.router\.gate\.weight", target_patterns:"mlp.gate.weight"),
                new WeightRenaming(source_patterns:@"mlp\.expert_bias", target_patterns:"mlp.e_score_correction_bias"),
                new WeightRenaming(source_patterns:@"mlp\.shared_mlp\.", target_patterns:"mlp.shared_experts.")
            ]);

            mapping["qwen3_5_moe_text"] = clone(mapping["qwen3_5_text"]);
            mapping["qwen3_5_moe_text"].AddRange(clone(mapping["qwen2_moe"]));

            mapping["laguna"] = clone(mapping["qwen2_moe"]);
            mapping["laguna"].AddRange([
                new WeightRenaming("mlp.experts.e_score_correction_bias", "mlp.gate.e_score_correction_bias"),
                new WeightRenaming("mlp.shared_expert.", "mlp.shared_experts.")
            ]);

            // A.X-K1 checkpoints store the MoE output norm at the decoder-layer level.
            mapping["axk1"] = clone(mapping["qwen2_moe"]);
            mapping["axk1"].AddRange([
                new WeightRenaming("post_mlp_layernorm", "mlp.post_mlp_layernorm")
            ]);

            mapping["qwen4_exp_text"] = clone(mapping["qwen3_5_moe_text"]);
            mapping["qwen4_exp_text"].AddRange([
                    new WeightConverter(
                source_patterns:"ngram_embedding.shard_*.weight",
                target_patterns:"ngram_embedding.weight",
                operations: [new Concatenate(dim :0, num_shards_attribute:"split_ngram_parts")],
                // The size of the embedding is ~95 GiB, so we cannot afford to perform the Cat on device, as it will need
                // a temporary memory buffer of the same size
                force_cpu: true
            )
            ]);

            mapping["MtpModel"] = [
                new PrefixChange(prefix_to_remove :"model"),
                new PrefixChange(prefix_to_remove :"mtp"),
                new WeightRenaming(source_patterns :".shared_head.norm.", target_patterns :".post_norm."),
                new WeightRenaming(source_patterns :".mtp_block.enorm.", target_patterns :".enorm."),
                new WeightRenaming(source_patterns :".mtp_block.hnorm.", target_patterns :".hnorm."),
                new WeightRenaming(source_patterns :".mtp_block.eh_proj.", target_patterns :".eh_proj."),
                new WeightRenaming(source_patterns :".mtp_block.post_norm.", target_patterns :".post_norm."),
                // Inkling checkpoint layout: per-depth extras sit at `layers.{k}.` while the decoder block
                // is nested under `layers.{k}.transformer_block.`; the main-model conversions (applied after)
                // rename the block internals
                new WeightRenaming(source_patterns :@"\.hidden_norm\.", target_patterns :@".hnorm."),
                new WeightRenaming(source_patterns :@"\.embed_norm\.", target_patterns :@".enorm."),
                new WeightRenaming(source_patterns :@"\.input_proj\.", target_patterns :@".eh_proj."),
                new WeightRenaming(source_patterns :@"^chain_norm\.", target_patterns :@"shared_post_norm."),
                new WeightRenaming(source_patterns :@"layers\.(\d+)\.transformer_block\.", target_patterns :@"layers.\1.mtp_block.")
            ];

            mapping["kimi_linear"] = [
                // Forget gate weights are attached to the forget gate module instead of the attention
                new WeightRenaming(source_patterns :@"self_attn\.f_a_proj\.", target_patterns :@"self_attn.forget_gate.f_a_proj."),
                new WeightRenaming(source_patterns :@"self_attn\.f_b_proj\.", target_patterns :@"self_attn.forget_gate.f_b_proj."),
                new WeightRenaming(source_patterns :@"self_attn\.dt_bias", target_patterns :@"self_attn.forget_gate.dt_bias"),
                new WeightRenaming(source_patterns :@"self_attn\.A_log", target_patterns :@"self_attn.forget_gate.A_log"),
                // Conv weights are stacked before runtime
                new WeightConverter(
                    source_patterns :[
                        "self_attn.q_conv1d.weight",
                        "self_attn.k_conv1d.weight",
                        "self_attn.v_conv1d.weight",
                    ],
                    target_patterns :["self_attn.conv1d.weight"],
                    operations: [new Concatenate(dim :0)]
                ),
                // Rename MoEs so they have the same prefix as the MLPs
                new WeightRenaming(source_patterns :@"\.block_sparse_moe\.", target_patterns :@"\.mlp\."),
                // Concatenate w1 (gate) and w3 (up) weights into a single weight and merge across experts
                new WeightConverter(
                    source_patterns :[
                        @"\.experts.*.w1.weight",
                        @"\.experts.*.w3.weight",
                    ],
                    target_patterns :[@"\.experts.gate_up_proj"],
                    operations:[new MergeModulelist(dim :0), new Concatenate(dim :1)]
                ),
                // Merge w2 (down) weights across experts
                new WeightConverter(
                    source_patterns :@"\.experts.*.w2.weight",
                    target_patterns :@"\.experts.down_proj",
                    operations:[new MergeModulelist(dim :0)]
                ),
            ];

            foreach (var item in _MODEL_TO_CONVERSION_PATTERN)
            {
                var model_type = item.Key;
                var base_pattern = item.Value;

                if (mapping.ContainsKey(model_type))
                {
                    continue;
                }

                mapping[model_type] = clone(mapping[base_pattern]);
            }

            return mapping;
        }
    }
}
