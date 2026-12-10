using PyException.common;
using SharpUtility.Extension;
using SharpUtility.Helper;

namespace TransformersSharp.pipelines.@base
{
    public class PipelineRegistry
    {
        public Dictionary<string, Dictionary<string, dynamic>> supported_tasks { get; set; }
        public Dictionary<string, string> task_aliases { get; set; }

        public PipelineRegistry(Dictionary<string, Dictionary<string,dynamic>> supported_tasks, Dictionary<string, string> task_aliases)
        {
            this.supported_tasks = supported_tasks;
            this.task_aliases = task_aliases;
        }

        public List<string> getSupportedTasks()
        {
            var supported_task = Enumerable.Concat(supported_tasks.Keys, this.task_aliases.Keys).ToList();

            supported_task.Sort();

            return supported_task;
        }

        public (string, Dictionary<string,dynamic>, Dictionary<string,string>) check_task(string task)
        {
            if (this.task_aliases.ContainsKey(task))
            {
                task = this.task_aliases[task];
            }

            if (this.supported_tasks.ContainsKey(task))
            {
                var targeted_task = this.supported_tasks[task];

                return (task, targeted_task, null);
            }

            throw new KeyError($"Unknown task {task}, available tasks are {this.getSupportedTasks().ToFridenlyString()}");
        }

        public void register_pipeline(string task, Type pipeline_class, dynamic pt_model = null, Dictionary<string, dynamic> @default = null, string type = null)
        {
            if (this.supported_tasks.ContainsKey(task))
            {
                LogHelper.LogWarnning($"{task} is already registered. Overwriting pipeline for task {task}...");
            }

            if (pt_model is null)
            {
                pt_model = new List<dynamic>();
            }
            else if (!ObjectHelper.IsTuple(pt_model))
            {
                pt_model = new List<dynamic>() { pt_model };
            }

            var task_impl = new Dictionary<string, dynamic> { { "impl", pipeline_class }, { "pt", pt_model } };

            if (@default is not null)
            {
                if (!@default.ContainsKey("model"))
                {
                    @default = new Dictionary<string, dynamic>() { { "model", @default } };
                }

                task_impl["default"] = @default;
            }

            if(type is not null)
            {
                task_impl["type"] = type;
            }

            this.supported_tasks[task] = task_impl;

            //pipeline_class._registered_impl = new Dictionary<string, dynamic>() { { task, task_impl } }; ////to do
        }

        public Dictionary<string,Dictionary<string,dynamic>> to_dict()
        {
            return this.supported_tasks;
        }
    }
}
