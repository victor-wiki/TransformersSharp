namespace TransformersSharp.tokenization_utils
{
    /// <summary>
    /// AddedToken represents a token to be added to a Tokenizer An AddedToken can have special options defining the
    /// way it should behave.
    /// 
    /// The `normalized` will default to `not special` if it is not specified, similarly to the definition in `tokenizers`.
    /// </summary>
    public class AddedToken
    {
        public string content { get; set; }
        public bool single_word { get; set; }
        public bool lstrip { get; set; }
        public bool rstrip { get; set; }
        public bool special { get; set; }
        public bool normalized { get; set; }


        public AddedToken(string content, bool single_word = false, bool lstrip = false, bool rstrip = false, bool special = false, bool? normalized = null)
        {
            this.content = content;
            this.single_word = single_word;
            this.lstrip = lstrip;
            this.rstrip = rstrip;
            this.special = special;
            this.normalized = normalized is not null ? normalized.Value : !special;
        }

        public override string ToString()
        {
            return this.content;
        }
    }
}
