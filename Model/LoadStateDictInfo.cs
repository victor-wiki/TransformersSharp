using TransformersSharp.modeling_utils;
using TransformersSharp.utils;

namespace TransformersSharp.Model
{
    /// <summary>
    /// Mutable container for state-dict loading results and diagnostics. Each entry in this structure is mutable,
    /// and will usually be mutated in-place during the loading pipeline.
    /// </summary>
    public class LoadStateDictInfo
    {
        public HashSet<string> missing_keys { get; set; }
        public HashSet<string> unexpected_keys { get; set; }
        public HashSet<(string, List<long>, List<long>)> mismatched_keys { get; set; }
        public List<string> error_msgs { get; set; }
        public Dictionary<string, string> conversion_errors { get; set; }
        public HashSet<string> skipped_pp_keys { get; set; }

        public List<string> missing_and_mismatched()
        {
            return this.missing_keys.Union(this.mismatched_keys.Select(item => item.Item1)).ToList();
        }

        /// <summary>
        /// Generate the minimal table of a loading report.
        /// </summary>
        /// <param name="model"></param>
        /// <returns></returns>
        public string create_loading_report(PreTrainedModel model = null)
        {
            var term_w = loading_report.get_terminal_width();

            var rows = new List<List<string>>();
            var tips = "\n\nNotes:";

            if (this.unexpected_keys != null && this.unexpected_keys.Count > 0)
            {
                tips += $"\n- {loading_report.style("UNEXPECTED:", "orange")}\t" + loading_report.style(
                "can be ignored when loading from different task/architecture; not ok if you expect identical arch.",
                "italic");
            }

            foreach (var k in loading_report.update_key_name(this.unexpected_keys))
            {
                var status = loading_report.style("MISSING", "red");

                rows.Add([k, status, ""]);
            }

            if (this.mismatched_keys != null && this.mismatched_keys.Count > 0)
            {
                tips += $"\n- {loading_report.style("MISMATCH:", "yellow")}\t"
                        + loading_report.style("ckpt weights were loaded, but they did not match the original empty weight shapes.", "italic");

                var iterator = this.mismatched_keys.ToDictionary(item => item.Item1, item => (item.Item2, item.Item3));

                foreach (var item in loading_report.update_key_name(iterator))
                {
                    var key = item.Key;
                    var value = item.Value;
                    var shape_ckpt = value.Item1;
                    var shape_model = value.Item2;

                    var status = loading_report.style("MISMATCH", "yellow");
                    var data = new List<string>() { key, status, $"Reinit due to size mismatch - ckpt: {shape_ckpt} vs model:{shape_model}" };

                    rows.Add(data);
                }
            }

            if (this.conversion_errors != null && this.conversion_errors.Count > 0)
            {
                tips += $"\n- {loading_report.style("CONVERSION:", "purple")}\t"
                    + loading_report.style("originate from the conversion scheme", "italic");

                foreach (var item in loading_report.update_key_name(this.conversion_errors))
                {
                    var k = item.Key;
                    var v = item.Value;

                    var status = loading_report.style("CONVERSION", "purple");
                    var _details = $"\n\n{v}\n\n";

                    rows.Add([k, status, _details]);
                }
            }

            dynamic stage = model?.pp_stage;

            if (stage is not null)
            {
                ////to do
            }

            // If nothing is wrong, return None
            if (rows.Count == 0)
            {
                return null;
            }

            var headers = new List<string>() { "Key", "Status" };

            if (term_w > 200)
            {
                headers.Add("Details");
            }
            else
            {
                headers.AddRange(["", ""]);
            }

            var table = loading_report.make_table(rows, headers: headers);

            var report = table + tips;

            return report;
        }

        public Dictionary<string, dynamic> to_dict()
        {
            // Does not include the `conversion_errors` to be coherent with legacy reporting in the tests
            return new Dictionary<string, dynamic>()
            {
                {"missing_keys", this.missing_keys },
                {"unexpected_keys", this.unexpected_keys },
                {"mismatched_keys", this.mismatched_keys },
                {"error_msgs", this.error_msgs }
            };
        }
    }
}
