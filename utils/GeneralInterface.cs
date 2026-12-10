namespace TransformersSharp.utils
{
    /// <summary>
    /// Dict-like object keeping track of a class-wide mapping, as well as a local one. Allows to have library-wide
    /// modifications through the class mapping, as well as local modifications in a single file with the local mapping.
    /// </summary>
    public class GeneralInterface
    {
        protected Dictionary<string, Delegate> _global_mapping = new Dictionary<string, Delegate>();
        protected Dictionary<string, Delegate> _local_mapping = new Dictionary<string, Delegate>();

        // Class instance object, so that a call to `register` can be reflected into all other files correctly, even if
        // a new instance is created (in order to locally override a given function)
        public virtual Dictionary<string, Delegate> global_mapping
        {
            get { return this._global_mapping; }
            set { this._global_mapping = value; }
        }

        public virtual Dictionary<string, Delegate> local_mapping
        {
            get { return this._local_mapping; }
            set { this._local_mapping = value; }
        }

        public List<string> valid_keys()
        {
            return this.global_mapping.Keys.ToList();
        }

        public List<string> keys()
        {
            return this.global_mapping.Keys.ToList();
        }

        public dynamic get(string key, dynamic defaultValue = null)
        {
            return this.local_mapping.GetValueOrDefault(key)?? this.global_mapping.GetValueOrDefault(key)?? defaultValue;
        }
    }
}
