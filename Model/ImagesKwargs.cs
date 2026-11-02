namespace TransformersSharp.Model
{
    public class ImagesKwargs
    {
        public bool? do_convert_rgb { get; set; }
        public bool? do_resize { get; set; }
        public dynamic size { get; set; }
        public bool? default_to_square { get; set; }
        public dynamic crop_size { get; set; }
        public dynamic resample { get; set; }
        public bool? do_rescale { get; set; }
        public float? rescale_factor { get; set; }
        public bool? do_normalize { get; set; }
        public dynamic image_mean { get; set; }
        public dynamic image_std { get; set; }
        public bool? do_pad { get; set; }
        public dynamic pad_size { get; set; }
        public bool? do_center_crop { get; set; }
        public dynamic data_format { get; set; }
        public dynamic input_data_format { get; set; }
        public dynamic device { get; set; }
        public dynamic return_tensors { get; set; }
        public bool? disable_grouping { get; set; }
        public int? image_seq_length { get; set; }
    }
}
