using HuggingFaceHubSharp.utils;
using Newtonsoft.Json.Linq;
using SharpUtility.Helper;
using System;
using System.Collections.Generic;
using System.Text;
using TorchSharp.Modules;
using static Tensorboard.CostGraphDef.Types;

namespace TransformersSharp.tokenization
{
    public class ExtensionsTrie : Trie
    {
        public ExtensionsTrie(List<dynamic> args) : base(args)
        {
        }

        public List<string> extensions(string prefix)
        {
            var prefix_node = this._get_node(prefix);
            var ret = this._collect_tokens(prefix_node);

            return EnumerableHelper.Concat([prefix], ret);
        }

        /// <summary>
        /// Retrieves the node corresponding to the given token in the Trie.
        /// </summary>
        /// <param name="token">token (str): The token for which the corresponding node needs to be retrieved.</param>
        /// <returns>The node in the Trie corresponding to the given token.</returns>
        private Dictionary<char, dynamic> _get_node(string token)
        {
            var node = this.data;

            foreach (var @char in token)
            {
                if (!node.ContainsKey(@char))
                {
                    break;
                }

                node = node[@char];
            }

            return node;
        }

        /// <summary>
        /// Generates all tokens in the Trie starting from a given node.
        /// </summary>
        /// <param name="node">The node in the Trie from which tokens need to be generated.</param>
        /// <returns>List of tokens generated from the given node.</returns>
        private List<string> _collect_tokens(Dictionary<char, dynamic> node)
        {
            List<string> tokens = node.ContainsKey(this._termination_char) ? [this._termination_char.ToString()] : [];

            foreach(var (token, subtrie_head) in node)
            {
                if(token != this._termination_char)
                {
                    List<string> subtokens = this._collect_tokens(subtrie_head);

                    tokens.AddRange(EnumerableHelper.Concat([token.ToString()], subtokens));
                }
            }

            return tokens;
        }
    }
}
