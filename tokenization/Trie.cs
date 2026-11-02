using SharpUtility.Helper;

namespace TransformersSharp.tokenization
{
    /// <summary>
    /// Creates a Trie out of a list of words. The trie is used to split on `added_tokens` in one pass
    /// Loose reference https://en.wikipedia.org/wiki/Trie
    /// </summary>
    public class Trie
    {
        public List<string> _tokens = null;
        private char _termination_char;
        public Dictionary<char, dynamic> data { get; set; }

        public Trie(Dictionary<string, dynamic> args)
        {
            args ??= new Dictionary<string, dynamic>();

            this.data = new Dictionary<char, dynamic>();
            this._tokens = new List<string>();
            this._termination_char = default(char);
            this.update(args);
        }

        /// <summary>
        /// Updates the Trie with new tokens provided as arguments.
        /// </summary>
        /// <param name="args"></param>
        public void update(Dictionary<string, dynamic> args)
        {
            foreach (var token in args.Keys) ////to do
            {
                this.add(token);
            }
        }

        /// <summary>
        /// Passes over every char (utf-8 char) on word and recursively adds it to the internal `data` trie representation.
        /// The special key `""` in `this._termination_char` is used to represent termination.
        /// 
        /// This function is idempotent, adding twice the same word will leave the trie unchanged
        /// </summary>
        /// <param name="word"></param>
        public void add(string word)
        {
            if (string.IsNullOrEmpty(word))
            {
                return;
            }

            this._tokens.Add(word);
            var @ref = this.data;

            foreach (var @char in word)
            {
                @ref[@char] = new Dictionary<char, dynamic>();

                @ref = @ref[@char];
            }

            @ref[this._termination_char] = 1;
        }

        /// <summary>
        /// Will look for the words added to the trie within `text`. Output is the original string split along the
        /// boundaries of the words found.
        /// 
        /// This trie will match the longest possible word first !
        /// </summary>
        /// <param name="text"></param>
        /// <returns></returns>
        public List<string> split(string text)
        {
            // indexes are counted left of the chars index.
            // "hello", index 0, is left of h, index 1 is between h and e.
            // index 5 is right of the "o".

            // States are going to capture every possible start (indexes as above)
            // as keys, and have as values, a pointer to the position in the trie
            // where we're at. This is a partial match for now.
            // This enables to keep track of multiple matches while we're iterating
            // the string
            // If the trie contains, "blowing", and "lower" and we encounter the
            // string "blower", we need to split into ["b", "lower"].
            // This is where we need to keep track of multiple possible starts.
            var states = new OrderedDictionary<int, List<string>>();

            // This will contain every indices where we need
            // to cut.
            // We force to cut at offset 0 and len(text) (added later)
            var offsets = new List<int>() { 0 };

            // This is used by the lookahead which needs to skip over
            // some text where the full match exceeded the place in the initial
            // for loop
            var skip = 0;

            // Main loop, Giving this algorithm O(n) complexity
            for (var current = 0; current < text.Length; current++)
            {
                char current_char = text[current];

                if (skip > 0 && current < skip)
                {
                    // Prevents the lookahead for matching twice
                    // like extra_id_100 and id_100
                    continue;
                }

                // This will track every state
                // that stop matching, we need to stop tracking them.
                // If we look at "lowball", we're going to match "l" (add it to states), "o", "w", then
                // fail on "b", we need to remove 0 from the valid states.
                var to_remove = new List<int>();

                // Whenever we found a match, we need to drop everything
                // this is a greedy algorithm, it will match on the first found token
                var reset = false;

                // In this case, we already have partial matches (But unfinished)
                foreach (var item in states)
                {
                    var start = item.Key;
                    var trie_pointer = item.Value;
                    int? lookahead_index = null;
                    int? end = null;

                    if (trie_pointer.Contains(""))
                    {
                        // This is a final match, we need to reset and
                        // store the results in `offsets`.

                        // Lookahead to match longest first
                        // Important in case of extra_id_1 vs extra_id_100
                        // Here we are also actively looking for other earlier partial
                        // matches
                        // "[CLS]", "L", we need to match CLS even if L is special
                        foreach (var item2 in states)
                        {
                            var lookstart = item2.Key;
                            var looktrie_pointer = item2.Value;

                            if (lookstart > start)
                            {
                                // This partial match is later, we can stop looking
                                break;
                            }
                            else if (lookstart < start)
                            {
                                // This partial match is earlier, the trie pointer
                                // was already updated, so index is + 1
                                lookahead_index = current + 1;
                                end = current + 1;
                            }
                            else
                            {
                                // Here lookstart == start and
                                // looktrie_pointer == trie_pointer
                                // It wasn't updated yet so indices are current ones
                                lookahead_index = current;
                                end = current;
                            }

                            char? next_char = lookahead_index < text.Length ? text[lookahead_index.Value] : null;

                            if (looktrie_pointer.Contains(""))
                            {
                                start = lookstart;
                                end = lookahead_index;
                                skip = lookahead_index.Value;
                            }

                            while (looktrie_pointer.Contains(next_char?.ToString()))
                            {
                                looktrie_pointer = null;// looktrie_pointer[(int)next_char.Value]; ////to do
                                lookahead_index += 1;

                                if (looktrie_pointer.Contains(""))
                                {
                                    start = lookstart;
                                    end = lookahead_index;
                                    skip = lookahead_index.Value;
                                }

                                if (lookahead_index == text.Length)
                                {
                                    // End of string
                                    break;
                                }

                                next_char = text[lookahead_index.Value];
                            }
                            // End lookahead


                        }

                        // Storing and resetting
                        offsets.Add(start);
                        offsets.Add(end.Value);
                        reset = true;
                        break;
                    }
                    else if (trie_pointer.Contains(current_char.ToString())) ////to do
                    {
                        // The current character being looked at has a match within the trie
                        // update the pointer (it will be stored back into states later).
                        trie_pointer = null;// trie_pointer[current_char]; ////to do

                        // Storing back the new pointer into the states.
                        // Partial matches got longer by one.
                        states[start] = trie_pointer;
                    }
                    else
                    {
                        // The new character has not match in the trie, we need
                        // to stop keeping track of this partial match.
                        // We can't do it directly within the loop because of how
                        // python iteration works
                        to_remove.Add(start);
                    }
                }

                // Either clearing the full start (we found a real match)
                // Or clearing only the partial matches that didn't work.
                if (reset)
                {
                    states = new OrderedDictionary<int, List<string>>();
                }
                else
                {
                    foreach (var start in to_remove)
                    {
                        states.Remove(start);
                    }
                }

                // If this character is a starting character within the trie
                // start keeping track of this partial match.
                if (current >= skip && this.data.ContainsKey(current_char))
                {
                    states[current] = this.data[current_char];
                }
            }

            // We have a cut at the end with states.
            foreach (var (start, trie_pointer) in states)
            {
                if (trie_pointer.Contains(""))
                {
                    // This is a final match, we need to reset and
                    // store the results in `offsets`.
                    var end = text.Length;
                    offsets.Add(start);
                    offsets.Add(end);

                    // Longest cut is always the one with lower start so the first
                    // item so we need to break.
                    break;
                }
            }

            return this.cut_text(text, offsets);
        }

        public List<string> cut_text(string text, List<int> offsets)
        {
            // We have all the offsets now, we just need to do the actual splitting.
            // We need to eventually add the first part of the string and the eventual
            // last part.
            offsets.Add(text.Length);
            var tokens = new List<string>();
            var start = 0;

            foreach (var end in offsets)
            {
                if (start > end)
                {
                    LogHelper.LogError("There was a bug in Trie algorithm in tokenization. Attempting to recover. Please report it anyway.");

                    continue;
                }
                else if (start == end)
                {
                    // This might happen if there's a match at index 0
                    // we're also preventing zero-width cuts in case of two
                    // consecutive matches
                    continue;
                }

                tokens.Add(text.Substring(start, end - start));
                start = end;
            }

            return tokens;
        }
    }
}
