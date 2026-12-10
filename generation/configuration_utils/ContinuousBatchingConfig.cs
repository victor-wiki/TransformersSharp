using System;
using System.Collections.Generic;
using System.Text;
using TransformersSharp.tokenization;
using static Tensorboard.CostGraphDef.Types;

namespace TransformersSharp.generation.configuration_utils
{
    /// <summary>
    /// Class that holds arguments relative to continuous batching, when using continuous batching through the
    /// `generate_batch` method or the `continuous_batching_context_manager` context manager.
    /// </summary>
    public class ContinuousBatchingConfig
    {
        // Size of each KV cache block. Must be at least 4 (and for an efficient cache, it should be well above that).
        public int block_size { get; set; } = 256;

        // The number of blocks used in the KV cache and the maximum number of tokens in a batch. Once the block size is set,
        // these can be auto inferred using GPU size.
        public int? num_blocks { get; set; }
        public int? max_batch_tokens { get; set; }

        // The max percentage of free GPU memory (after the model is loaded) to use for the KV cache. If None, auto resolved
        // to 0.9 (no logit processing) or 0.8 (logit processing) to leave headroom for temporary tensors.
        public float? max_memory_percent { get; set; }

        // The maximum number of requests in a batch. Helps limiting the memory footprint of the logits, which scale with the
        // vocabulary size.
        public int? max_requests_per_batch { get; set; }

        // This is only used in the flash_attn_with_kvcache fast decode path to dimension the block table. If it is set to 0,
        // the fast decode path will not be used. Auto-inferred from GPU memory when `None` (default).
        public int? max_blocks_per_request { get; set; }

        // Block sharing can only be allowed, but never forced: some model just do not support it. If you only have a few
        // short prompts, but long generation lengths, you might want to disable block sharing.
        public bool allow_block_sharing { get; set; } = true;

        // Enables asynchronous batching. This removes the CPU overhead from the continuous batching loop, at the cost of
        // doubling the VRAM usage. If None, will be automatically detected.
        public bool? use_async_batching { get; set; }

        // Enables cuda graphs. This can be a tuple of booleans (one for the varlen path and one for the decode fast path), a
        // boolean which will apply to both paths, or None (automatically inferred). After calling `decide_use_cuda_graphs`,
        // the attribute will ALWAYS be a tuple of booleans.
        public dynamic use_cuda_graph { get; set; }

        // If any of these parameters are set to a non-default, CUDA graphs will be used. Otherwise we automatically infer
        //if they should be turned on. Padding interval sizes are in tokens and further explained in the docstring at the
        // top of the continuous_batching/continuous_api.py file.
        public int q_padding_interval_size { get; set; } = 0;
        public int kv_padding_interval_size { get; set; } = 0;

        // Compile configs for the two execution paths. If None, uses the compile_config from generation_config as fallback.
        public CompileConfig varlen_compile_config { get; set; }
        public CompileConfig decode_compile_config { get; set; }
        // Compile level for the executions path, if no compile config is provided for the path. Default is 0 (no compile).
        // Level 1: `mode=default, dynamic=true`
        // Level 2: `mode=max-autotune-no-cudagraphs, dynamic=true`
        // Level 3: `mode=max-autotune-no-cudagraphs, dynamic=false`
        public int default_compile_level { get; set; }

        // Scheduler type. FIFO by default. For all types available, checks SCHEDULER_MAPPING in scheduler.py
        public string scheduler_type { get; set; } = "fifo";
        // Safety margin: if the number of free blocks falls below (safety_margin * num_blocks), then new prefill requests
        // will not be scheduled to prioritize decoding active requests. Defaults to None (use class default).
        public float? safety_margin { get; set; }

        // Whether to generate log probabilities, which is the log of the softmax of the processed logits. If true, the log
        // probabilities will be returned along with the generated tokens in the generation output.
        public bool return_logprobs { get; set; }

        // An optional seed for generation. If not specified, the internal seed will be set to a random value.
        public int? seed { get; set; }

        // CPU swap space in GiB for KV cache offloading. When the GPU cache is full and a request must be evicted, its KV
        // cache is copied to this pre-allocated pinned CPU buffer instead of being discarded. Default to 0.0 GiB. You can
        // also set this to None to dimension the pool using only the safety threshold, but this will error out if psutil is
        // not available.
        // TODO: use async transfer and move this to a non-zero value
        public float? cpu_offload_space { get; set; }
        // Safety cap: if cpu_offload_space exceeds this fraction of total system RAM, it is clamped. Set to 0.0 to disable
        // offloading.
        public float cpu_offload_space_safety_threshold { get; set; } = 0.8f;

        // The parameters below are mostly useful in the context of serving
        public int max_queue_size { get; set; }

        // Enables per-request logits processor parameters. When enabled, each request can specify its own values (e.g.,
        // temperature) via logits_processor_kwargs. When disabled, all requests use the default values.
        public bool per_request_processors { get; set; }
        // When true, processors explicitly marked as unsupported are removed with a warning. When false, all processors
        // are kept but warnings are logged for unsupported/unknown ones.
        public bool drop_unsupported_processors { get; set; } = true;

        // Disable NCCL's safety net for parallel graph-captured communications. This means it is no longer safe to replay a
        // CUDA graph with NCCL communication at the same time as 1. another CUDA graph with captured comms 2. an eager comm.
        // This is turned on by default because the above never happens in CB and this gives a nice perf boost.
        public bool disable_nccl_graph_mixing { get; set; } = true;

        // The time (in seconds) after which a CPU communication will timeout and the process will crash. Leave to None for
        // no timeout. Default is 300 seconds. This exists because dist has a gloo timeout of 30 minutes, which is way too
        // long for almost all use cases.
        public float? cpu_group_timeout { get; set; } = 300.0f;

        // Deprecated arguments
        public bool? use_default_compile_configs { get; set; }
        public int? max_cached_graphs { get; set; }        
    }
}
