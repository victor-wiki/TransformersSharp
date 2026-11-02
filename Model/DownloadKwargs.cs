namespace TransformersSharp.Model
{
    public class DownloadKwargs
    {
        public string arg_name { get; set; }
        public string cache_dir { get; set; }
        public bool force_download { get; set; }
        public Dictionary<string, string> proxies { get; set; }
        public bool local_files_only { get; set; }
        public dynamic token { get; set; }
        public string revision { get; set; }
        public string subfolder { get; set; }
        public string commit_hash { get; set; }        
    }
}
