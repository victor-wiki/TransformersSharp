using NumSharp;
using SharpUtility.Helper;
using System.Drawing;
using static TorchSharp.torch;

namespace TransformersSharp.utils
{
    public class video_utils
    {
        /// <summary>
        /// Ensure that the input is a list of videos. If the input is a single video, it is converted to a list of length 1.
        /// If the input is a batch of videos, it is converted to a list of 4D video arrays. Videos passed as list `PIL.Image`
        /// frames are converted to 4D arrays.
        /// 
        /// We assume that all inputs in the list are in the same format, based on the type of the first element.
        /// </summary>
        /// <param name="videos"></param>
        /// <returns></returns>
        public static dynamic make_batched_videos(dynamic videos)
        {
            // Early exit for deeply nested list of image frame paths. We shouldn't flatten them
            try
            {
                if (ObjectHelper.IsListOrTuple(videos[0][0]) && videos[0][0][0] is string)
                {
                    return null; // videos.SelectMany(item => item.Select(t => t.image_paths)).ToList(); ////to do
                }
            }
            catch (Exception ex)
            {

            }

            if (is_batched_video(videos))
            {
                return convert_pil_frames_to_video(videos.ToList());
            }
            else if(videos is string || is_valid_video(videos))
            {
                return convert_pil_frames_to_video(new List<dynamic> { videos });
            }
            // only one frame passed, thus we unsqueeze time dim
            else if(image_utils.is_valid_image(videos))
            {
                if(videos is Image)
                {
                    videos = np.array(videos);
                }

                return new List<Tensor>() { videos[TensorIndex.None, TensorIndex.Ellipsis] };
            }
            else if(!(ObjectHelper.IsListOrTuple(videos)))
            {
                throw new ValueError("Invalid video input. Expected either a list of video frames or an input of 4 or 5 dimensions, but got" +
                    $" type {videos.GetType().Name}.");
            }

            //  Recursively flatten any nested structure
            var flat_videos_list = new List<dynamic>();
            
            foreach(var item in videos)
            {
                if(item is string || is_valid_video(item))
                {
                    flat_videos_list.Add(item);
                }
                else if(ObjectHelper.IsListOrTuple(item) && item is not null) ////to do
                {
                    flat_videos_list.AddRange(make_batched_videos(item));
                }
            }

            flat_videos_list = convert_pil_frames_to_video(flat_videos_list);

            return flat_videos_list;
        }

        public static bool is_batched_video(dynamic videos)
        {
            if (ObjectHelper.IsListOrTuple(videos))
            {
                return is_valid_video(videos[0]);
            }
            else if((generic.is_numpy_array(videos) || generic.is_torch_tensor(videos)) && videos.ndim == 5)
            {
                return true;
            }

            return false;
        }

        public static bool is_valid_video(dynamic video)
        {
            if (!ObjectHelper.IsListOrTuple(video))
            {
                return (generic.is_numpy_array(video) || generic.is_torch_tensor(video)) && video.ndim == 4;
            }

            return video is not null; //&& video.All(item => is_valid_video_frame(item)); ////to do
        }

        public static bool is_valid_video_frame(dynamic frame)
        {
            return frame is Image || ((generic.is_numpy_array(frame) || generic.is_torch_tensor(frame)) && frame.ndim == 3);
        }

        /// <summary>
        /// Given a batch of videos, converts each video to a 4D array. If video is already in array type,
        /// it is simply returned. We assume that all inputs in the list are in the same format, based on the type of the first element.
        /// </summary>
        /// <param name="videos"></param>
        /// <returns></returns>
        public static dynamic convert_pil_frames_to_video(dynamic videos)
        {
            if (!(ObjectHelper.IsListOrTuple(videos[0]) && image_utils.is_valid_image(videos[0][0])))
            {
                return videos;
            }

            var video_converted = new List<dynamic>();

            foreach (var video in videos)
            {
                dynamic v = null; // video.Select(frame => np.array(frame)).ToList(); ////to do
                v = np.stack(video);
                video_converted.Add(v);
            }

            return video_converted;
        }
    }
}
