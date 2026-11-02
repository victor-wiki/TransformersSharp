namespace TransformersSharp.tokenizers
{
    /// <summary>
    /// The :class:`~tokenizers.Encoding` represents the output of a :class:`~tokenizers.Tokenizer`.
    /// 
    /// It holds all the information about the tokenized input, including the token IDs,
    /// token strings, attention masks, offsets, and more.This is the main data structure
    /// returned by :meth:`~tokenizers.Tokenizer.encode` and
    /// :meth:`~tokenizers.Tokenizer.encode_batch`.
    /// </summary>
    public class Encoding
    {
        public List<int> attention_mask { get; set; }
        public List<int> ids { get; set; }
        public int n_sequences { get; set; }
        public List<(int, int)> offsets { get; set; }
        public List<Encoding> overflowing { get; set; }
        public List<int?> sequence_ids { get; set; }
        public List<int> special_tokens_mask { get; set; }
        public List<string> tokens { get; set; }
        public List<int> type_ids { get; set; }
        public List<int?> word_ids { get; set; }
        public List<int?> words { get; set; }

        public virtual int? char_to_token(int char_pos, int sequence_index = 0) { return null; }
        public virtual int? char_to_word(int char_pos, int sequence_index = 0) { return null; }
        public virtual Encoding merge(List<Encoding> encodings, bool growing_offsets = true) { return null; }
        public virtual string pad(int length, Dictionary<string, dynamic> kwargs = null) { return "None"; }
        public virtual void set_sequence_id(int sequence_id) { }
        public virtual (int, int)? token_to_chars(int token_index) { return null; }
        public virtual int? token_to_sequence(int token_index) { return null; }
        public virtual int? token_to_word(int token_index) { return null; }
        public virtual string truncate(int max_length, int stride = 0, string direction = "right") { return "None"; }
        public virtual (int, int)? word_to_chars(int word_index, int sequence_index = 0) { return null; }
        public virtual (int, int)? word_to_tokens(int word_index, int sequence_index = 0) { return null; }
    }
}
