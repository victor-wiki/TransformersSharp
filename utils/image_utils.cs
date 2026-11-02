using PyException.common;
using SharpUtility.Helper;

namespace TransformersSharp.utils
{
    public class image_utils
    {
        /// <summary>
        /// Ensure that the output is a flat list of images. If the input is a single image, it is converted to a list of length 1.
        /// If the input is a nested list of images, it is converted to a flat list of images.
        /// </summary>
        /// <param name="images"></param>
        /// <param name="expected_ndims"></param>
        /// <returns></returns>
        public static dynamic make_flat_list_of_images(dynamic images, int expected_ndims=3)
        {
            // If the input is a nested list of images, we flatten it
            if(ObjectHelper.IsListOrTuple(images)
                //&& images.All(item=> item is (List<dynamic>, (float, float))
                //&& images.All(item=> is_valid_list_of_images(item) or item is not null) ////to do
                )
            {
                return null; //// images.SelectMany(item => item.Select(t => t)); ////to do
            }

            if(ObjectHelper.IsListOrTuple(images) && is_valid_list_of_images(images))
            {
                if (image_utils.is_pil_image(images[0]) || images[0].ndim == expected_ndims)
                {
                    return images;
                }

                if(images[0].ndim == expected_ndims + 1)
                {
                    return null; //// images.SelectMany(item => item.Select(t => t)); ////to do
                }
            }

            if(is_valid_image(images))
            {
                if(is_pil_image(images) || images.ndim == expected_ndims)
                {
                    return new List<dynamic>() { images };
                }

                if(images.ndim == expected_ndims + 1)
                {
                    return images as List<dynamic>; ////to do
                }
            }

            throw new ValueError($"Could not make a flat list of images from {images}");
        }

        public static bool is_valid_list_of_images(List<dynamic> images)
        {
            return images is not null && images.All(item => is_valid_image(item));
        }

        public static  bool is_valid_image(dynamic img)
        {
            return is_pil_image(img) || generic.is_numpy_array(img) || generic.is_torch_tensor(img);
        }

        public static bool is_pil_image(dynamic img)
        {
            return img is System.Drawing.Image; ////to do
        }
    }
}
