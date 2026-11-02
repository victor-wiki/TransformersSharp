using PyException.common;
using SharpUtility.Helper;

namespace TransformersSharp.utils
{
    public class audio_utils
    {
        /// <summary>
        /// Ensure that the output is a list of audio.
        /// </summary>
        /// <param name="audio"></param>
        /// <returns></returns>
        public static dynamic make_list_of_audio(dynamic audio)
        {
            // If it's a list of audios, it's already in the right format
            if (ObjectHelper.IsListOrTuple(audio) && is_valid_list_of_audio(audio)) ////to do
            {
                return audio;
            }

            // If it's a single audio, convert it to a list of
            if (is_valid_audio(audio))
            {
                return new List<dynamic>() { audio };
            }

            throw new ValueError("Invalid input type. Must be a single audio or a list of audio");
        }

        public static bool is_valid_list_of_audio(dynamic audio)
        {
            return audio is not null && (audio as List<dynamic>).All(item => is_valid_audio(item));
        }

        public static bool is_valid_audio(dynamic audio)
        {
            return generic.is_numpy_array(audio)
                || generic.is_torch_tensor(audio)
                || (ObjectHelper.IsListOrTuple(audio) && audio[0] is float);
        }
    }
}
