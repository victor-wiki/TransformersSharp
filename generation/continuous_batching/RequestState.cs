using System;
using System.Collections.Generic;
using System.Text;
using System.Timers;
using static Tensorboard.CostGraphDef.Types;

namespace TransformersSharp.generation.continuous_batching
{
    /// <summary>
    /// Tracks the state of a generation request through its lifecycle.
    /// </summary>
    public class RequestState
    {
        // Required fields
        public string request_id { get; set; }
        public List<int> initial_tokens { get; set; }  // Initial prompt tokens // TODO: rename this as prefill tokens

        // Optional fields (CB parameters)
        public bool streaming { get; set; }  // Whether to stream tokens as they're generated
        public bool record_timestamps { get; set; }   // Whether to record timestamps for the generated tokens

        // Optional fields (generation parameters)
        public int max_new_tokens { get; set; } = 20;  // Maximum number of new tokens to generate. None means no limit. Default to 20.
        public dynamic eos_token_id { get; set; }   // ID(s) of the end-of-sequence tokens. Only used in post-init.
        public int num_children { get; set; }   // Number of children requests
        public Dictionary<string, dynamic> logit_processor_kwargs { get; set; }   // Keyword arguments for the logits processor.

        // Internal fields (for scheduling)
        public List<int> tokens_to_process { get; set; }  // Tokens IDs currently being processed
        public List<int> generated_tokens { get; set; } // Generated tokens
        public List<float> logprobs { get; set; } // Log probabilities of the generated tokens
        public int position_offset { get; set; } // Current position in the sequence for position_ids
        public int allocated_blocks { get; set; }  // Number of blocks allocated to the request

        internal RequestStatus _status { get; set; } = RequestStatus.PENDING;  // Status of the request, hidden behind a property
        public HashSet<int> _eos_token_ids { get; set; } // IDs of the end-of-sequence tokens, formatted as a set

        // Internal fields (for tracking)
        public float created_time { get; set; } // Time the request was created
        public string error { get; set; } // Error message if the request failed
        public (float, float) lifespan { get; set; } = (-1, -1);  // (time request was no longer pending, time request finished)
        public List<float> _timestamps { get; set; } // Timestamps of the generated tokens
        private int _true_initial_tokens { get; set; }   // The true number of initial tokens, useful when soft resetting requests
        // TODO: remove the attribute above to _num_initial_tokens once initial_tokens is renamed

        // Fields overwritten in __post_init__
        private int _new_tokens_limit { get; set; } = 2147483647;  // An int to check the max number of new tokens w/out always comparing w/ None
        public List<int> remaining_prefill_tokens { get; set; }   // Initial tokens left to process
        public bool is_cpu_offloaded { get; set; }  // True when the request's KV cache is in the CPU swap pool
    }
}
