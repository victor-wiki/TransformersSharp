namespace TransformersSharp.Model
{
    public class TextKwargs
    {
        public dynamic text_pair { get; set; }
        public dynamic text_target { get; set; }
        public dynamic text_pair_target { get; set; }
        public bool? add_special_tokens { get; set; }
        public dynamic padding { get; set; }
        public dynamic truncation { get; set; }
        public int? max_length { get; set; }
        public int? stride { get; set; }
        public bool? is_split_into_words { get; set; }
        public int? pad_to_multiple_of { get; set; }
        public bool? return_token_type_ids { get; set; }
        public bool? return_attention_mask { get; set; }
        public bool? return_overflowing_tokens { get; set; }
        public bool? return_special_tokens_mask { get; set; }
        public bool? return_length { get; set; }
        public bool? verbose { get; set; }
        public string padding_side { get; set; }
        public bool? return_mm_token_type_ids { get; set; }
        public bool? return_text_replacement_offsets { get; set; }
        public dynamic return_tensors { get; set; }
    }
}
