
from .panorama import stitch_images as _stitch_images


def stitch_images(img1, img2):
    """
    Faster panorama stitching using fewer ORB features.
    """

    return _stitch_images(
        img1,
        img2,
        nfeatures=1000
    )
