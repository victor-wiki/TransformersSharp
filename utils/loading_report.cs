using PyException.common;
using SharpUtility.Helper;
using System.Text.RegularExpressions;
using TransformersSharp.Model;
using TransformersSharp.modeling_utils;

namespace TransformersSharp.utils
{
    public class loading_report
    {
        private static readonly string _DIGIT_RX = @"(?<=\.)(\d+)(?=\.|$)"; //numbers between dots or at the end
        private static readonly string _ansi_re = @"\x1b\[[0-9;]*m";

        public static Dictionary<string, string> PALETTE = new Dictionary<string, string>()
        {
            {"reset", "[0m"},
            {"red", "[31m"},
            {"yellow", "[33m"},
            {"orange", "[38;5;208m"},
            {"purple", "[35m"},
            {"green", "[32m"},
            {"bold", "[1m"},
            {"italic", "[3m"},
            {"dim", "[2m"}
        };

        /// <summary>
        /// Log a readable report about state_dict loading issues.
        /// </summary>
        /// <param name="model"></param>
        /// <param name="pretrained_model_name_or_path"></param>
        /// <param name="ignore_mismatched_sizes"></param>
        /// <param name="loading_info"></param>
        public static void log_state_dict_report(PreTrainedModel model, string pretrained_model_name_or_path, bool ignore_mismatched_sizes, LoadStateDictInfo loading_info)
        {
            string error_msg = null;

            // Re-raise errors early if needed
            if (loading_info.error_msgs.Count > 0)
            {
                error_msg = string.Join("\n\t", loading_info.error_msgs);

                if (error_msg.Contains("size mismatch"))
                {
                    error_msg += "\n\tYou may consider adding `ignore_mismatched_sizes=True` to `from_pretrained(...)` if appropriate.";
                }

                throw new RuntimeError($"Error(s) in loading state_dict for {model.GetType().Name}:\n\t{error_msg}");
            }

            // Pipeline-parallel details require walking the model state dict, so only collect them at info verbosity.
            var report_model = model;
            var report = loading_info.create_loading_report(report_model);

            if (report is null)
            {
                return;
            }

            var prelude = $"{PALETTE["bold"]}{model.GetType().Name} LOAD REPORT{PALETTE["reset"]} from: {pretrained_model_name_or_path}\n";

            string content = prelude + report;

            // Log the report as warning
            LogHelper.LogWarnning(content);

            Console.WriteLine(content);

            // Re-raise in those case, after the report
            if (loading_info.conversion_errors != null && loading_info.conversion_errors.Count > 0)
            {
                throw new RuntimeError("We encountered some issues during automatic conversion of the weights. For details look at the `CONVERSION` entries of " +
                    "the above report!");
            }

            if (!ignore_mismatched_sizes && loading_info.mismatched_keys != null && loading_info.mismatched_keys.Count > 0)
            {
                throw new RuntimeError("You set `ignore_mismatched_sizes` to `False`, thus raising an error. For details look at the above report!");
            }
        }

        public static int get_terminal_width()
        {
            var columns = Console.WindowWidth;

            if (columns <= 0)
            {
                columns = 80;
            }

            return columns;
        }

        /// <summary>
        /// Return color/style-formatted input `s` if `sys.stdout` is interactive, e.g. connected to a terminal.
        /// </summary>
        /// <param name="s"></param>
        /// <param name="color"></param>
        /// <returns></returns>
        public static string style(string s, string color)
        {
            if (!Console.IsOutputRedirected)
            {
                return $"{PALETTE[color]}{s}{PALETTE["reset"]}";
            }
            else
            {
                return s;
            }
        }

        /// <summary>
        /// Merge keys like 'layers.0.x', 'layers.1.x' into 'layers.{0, 1}.x'
        /// BUT only merge together keys that have the exact same value.
        /// Returns a new dict {merged_key: value}.
        /// </summary>
        /// <param name="mapping"></param>
        /// <returns></returns>
        public static dynamic update_key_name(dynamic mapping)
        {
            // (pattern, value) -> list[set[int]] (per-star index values)
            var not_mapping = false;

            Dictionary<string, string> dict = null;

            if (!ObjectHelper.IsDictionary(mapping))
            {
                dict = (mapping as HashSet<string>).ToDictionary(item => item, item => item);

                not_mapping = true;
            }
            else
            {
                dict = mapping as Dictionary<string, string>;
            }

            Dictionary<string, List<dynamic>> bucket = new Dictionary<string, List<dynamic>>();

            foreach (var (key, val) in dict)
            {
                var digs = Regex.Matches(key, _DIGIT_RX);
                var patt = _pattern_of(key);

                int i = 0;

                if (!bucket.ContainsKey(patt))
                {
                    bucket[patt] = new List<dynamic>();
                }

                foreach (Match d in digs)
                {
                    if (bucket[patt].Count <= i) ////to do
                    {
                        bucket[patt].Add(new List<dynamic>());
                    }

                    bucket[patt][i].Add(Convert.ToInt32(d.Value));

                    i++;
                }

                bucket[patt].Add(val);
            }

            var out_items = new OrderedDictionary<string, dynamic>();

            foreach (var (patt, values) in bucket)
            {
                var sets = values.SkipLast(1).ToList();
                var val = values.LastOrDefault();
                var parts = patt.Split('*');  // stars are between parts
                var final = parts[0];

                foreach (var i in RangeHelper.GetRange(1, parts.Length))
                {
                    if (i - 1 < sets.Count && sets[i - 1].Count > 0)
                    {
                        var insert = _fmt_indices((sets[i - 1] as List<dynamic>).Select(item => (int)item).OrderBy(item => item).ToList());

                        if (sets[i - 1].Count > 1)
                        {
                            final += "{" + insert + "}";
                        }
                        else
                        {
                            final += insert;
                        }
                    }
                    else
                    {
                        final += "*";
                    }

                    final += parts[i];
                }

                out_items[final] = val;
            }

            if (not_mapping)
            {
                return out_items.Keys.ToList();
            }

            return out_items;
        }

        /// <summary>
        /// Format a list of ints as single number, {a, ..., b}, or first...last.
        /// </summary>
        /// <param name="values"></param>
        /// <param name="cutoff"></param>
        /// <returns></returns>
        private static string _fmt_indices(List<int> values, int cutoff = 10)
        {
            if (values.Count == 1)
            {
                return values[0].ToString();
            }

            values = values.OrderBy(item => item).ToList();

            if (values.Count > cutoff)
            {
                return $"{values[0]}...{values.LastOrDefault()}";
            }

            return string.Join(", ", values);
        }

        /// <summary>
        /// Replace every dot-delimited integer with '*' to get the structure.
        /// </summary>
        /// <param name="key"></param>
        /// <returns></returns>
        private static string _pattern_of(string key)
        {
            return Regex.Replace(key, _DIGIT_RX, "*");
        }

        public static string make_table(List<List<string>> rows, List<string> headers)
        {
            // compute display widths while ignoring ANSI codes
            var cols = new List<List<string>>();

            if (rows.Count > 0)
            {
                var merged = Enumerable.Concat([headers], rows).ToList();

                int minLen = merged.Min(row => row.Count);

                for (int col = 0; col < minLen; col++)
                {
                    var column = new List<string>();

                    foreach (var row in merged)
                    {
                        column.Add(row[col]);
                    }

                    cols.Add(column);
                }
            }
            else
            {
                cols = new List<List<string>>() { headers };
            }

            var widths = cols.Select(col => col.Max(x => _strip_ansi(x).Length)).ToList();
            var header_line = string.Join(" | ", headers.Zip(widths, (h, w) => _pad(h, w)));
            var sep_line = string.Join("-+-", widths.Select(w => new string('-', w)));
            var body = rows.Select(r => string.Join(" | ", r.Zip(widths, (c, w) => _pad(c, w)))).ToList();

            return string.Join("\n", Enumerable.Concat([header_line, sep_line], body));
        }

        private static string _pad(string text, int width)
        {
            var t = text;
            var pad = Math.Max(0, width - _strip_ansi(t).Length);

            return t + new string(' ', pad);
        }

        private static string _strip_ansi(string s)
        {
            return Regex.Replace(s, _ansi_re, "");
        }
    }
}
