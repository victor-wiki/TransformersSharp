using TransformersSharp.utils;

namespace TransformersSharp.output_capturing
{
    /// <summary>
    /// Convenience wrapper around a ContextVar for usage with `torch.compile`.
    /// This behaves exactly as a `ContextVar`, except when compilation is triggered in which case it behaves as a simple
    /// global variable.This is useful as `torch.compile` cannot trace the `get` method of `ContextVar`. This however means
    /// that the access to the underlying variable is not thread-safe when compilation is triggered.
    /// </summary>
    public class CompileableContextVar<T>
    {
        public AsyncLocal<T> context_var { get; set; }
        public T global_var { get; set; }
        public bool compiling { get; set; }

        public CompileableContextVar(string name)
        {
            this.context_var = new AsyncLocal<T>();
            this.global_var = default(T);
            this.compiling = false;
        }

        public T get()
        {
            // Set was called before and compilation was already detected
            if(this.compiling)
            {
                return this.global_var;
            }
            else
            {
                return this.context_var.Value;
            }
        }

        public T set(T value)
        {
            if(import_utils.is_torchdynamo_compiling())
            {
                this.global_var = value;
                this.compiling = true;

                return default(T);
            }
            else
            {
                return this.context_var.Value = value;
            }
        }

        public void reset(T token)
        {
            if(this.compiling || token is null)
            {
                this.global_var = default(T);
                this.compiling = false;
            }
            else
            {
                //this.context_var.reset(token); ////to do                
            }
        }
    }
}
