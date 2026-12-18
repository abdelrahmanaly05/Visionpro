
import cv2
import numpy as np


class DisparityEstimator:
    """
    Computes a disparity map from a rectified stereo image pair.

    The returned disparity values are measured in pixels (float32).
    Invalid or non-positive disparity values are set to zero.
    """

    def __init__(self, num_disparities=16 * 6, block_size=15):

        if not isinstance(num_disparities, int):
            raise TypeError("num_disparities must be an integer.")

        if num_disparities <= 0 or num_disparities % 16 != 0:
            raise ValueError(
                "num_disparities must be a positive multiple of 16."
            )

        if not isinstance(block_size, int):
            raise TypeError("block_size must be an integer.")

        if block_size < 5 or block_size % 2 == 0:
            raise ValueError(
                "block_size must be an odd number greater than or equal to 5."
            )

        self.num_disparities = num_disparities
        self.block_size = block_size

        self.stereo = cv2.StereoBM_create(
            numDisparities=num_disparities,
            blockSize=block_size
        )

    @staticmethod
    def _to_grayscale(image, name):

        if image is None:
            raise ValueError(f"{name} image is empty.")

        if not isinstance(image, np.ndarray):
            raise TypeError(f"{name} image must be a NumPy array.")

        if image.dtype != np.uint8:
            raise TypeError(f"{name} image must have uint8 data type.")

        if image.size == 0:
            raise ValueError(f"{name} image is empty.")

        if image.ndim == 2:
            return image

        if image.ndim == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        raise ValueError(
            f"{name} image must be grayscale or a 3-channel BGR image."
        )

    def compute(self, left_img, right_img):
        """
        Compute pixel disparity from a rectified stereo pair.
        """

        left_gray = self._to_grayscale(left_img, "Left")
        right_gray = self._to_grayscale(right_img, "Right")

        if left_gray.shape != right_gray.shape:
            raise ValueError(
                "Left and right images must have identical dimensions."
            )

        height, width = left_gray.shape

        if width <= self.num_disparities:
            raise ValueError(
                "Image width must be greater than num_disparities."
            )

        if height < self.block_size:
            raise ValueError(
                "Image height must be at least block_size."
            )

        # OpenCV returns fixed-point disparity values.
        raw_disparity = self.stereo.compute(
            left_gray,
            right_gray
        )

        # Convert fixed-point values to pixel disparity.
        disparity = raw_disparity.astype(np.float32) / 16.0

        # Remove invalid and non-positive disparity values.
        disparity[disparity <= 0] = 0.0

        return disparity
