
import cv2
import numpy as np


def simple_blend(img1, img2_warped):
    """
    Blend two images on the same panorama canvas.
    """

    if img1 is None or img2_warped is None:
        raise ValueError("Input images cannot be empty.")

    if not isinstance(img1, np.ndarray) or not isinstance(img2_warped, np.ndarray):
        raise TypeError("Inputs must be NumPy arrays.")

    if img1.dtype != np.uint8 or img2_warped.dtype != np.uint8:
        raise TypeError("Expected uint8 images.")

    if (
        img1.ndim != 3 or img2_warped.ndim != 3
        or img1.shape[2] != 3 or img2_warped.shape[2] != 3
    ):
        raise ValueError("Expected three-channel BGR images.")

    if img1.shape != img2_warped.shape:
        raise ValueError("Both images must have identical dimensions.")

    mask1 = np.any(img1 > 0, axis=2)
    mask2 = np.any(img2_warped > 0, axis=2)

    result = np.zeros_like(img1)

    only1 = mask1 & ~mask2
    only2 = mask2 & ~mask1
    overlap = mask1 & mask2

    result[only1] = img1[only1]
    result[only2] = img2_warped[only2]

    if np.any(overlap):

        # Add a zero border so distanceTransform
        # always has background pixels around the image.
        padded1 = np.pad(
            mask1.astype(np.uint8),
            1,
            mode="constant",
            constant_values=0
        )

        padded2 = np.pad(
            mask2.astype(np.uint8),
            1,
            mode="constant",
            constant_values=0
        )

        distance1 = cv2.distanceTransform(
            padded1, cv2.DIST_L2, 3
        )[1:-1, 1:-1]

        distance2 = cv2.distanceTransform(
            padded2, cv2.DIST_L2, 3
        )[1:-1, 1:-1]

        total = distance1 + distance2

        weights1 = np.divide(
            distance1,
            total,
            out=np.full_like(distance1, 0.5),
            where=total > 0
        )

        weights2 = 1.0 - weights1

        blended = (
            img1.astype(np.float32) * weights1[:, :, None]
            + img2_warped.astype(np.float32) * weights2[:, :, None]
        )

        result[overlap] = np.clip(
            blended[overlap], 0, 255
        ).astype(np.uint8)

    return result
