
import cv2
import numpy as np


class DocumentBinarizer:
    """
    Converts document images into black-and-white images.
    """

    @staticmethod
    def _to_grayscale(image):

        if image is None:
            raise ValueError("Input image is empty.")

        if not isinstance(image, np.ndarray):
            raise TypeError("Input must be a NumPy array.")

        if image.dtype != np.uint8:
            raise TypeError("Expected uint8 image.")

        if image.size == 0:
            raise ValueError("Input image is empty.")

        if image.ndim == 2:
            return image.copy()

        if image.ndim == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        raise ValueError(
            "Expected a BGR or grayscale image."
        )

    @classmethod
    def otsu(cls, image):

        gray = cls._to_grayscale(image)

        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        return binary

    @classmethod
    def adaptive(cls, image, block_size=31, c=10):

        gray = cls._to_grayscale(image)

        if not isinstance(block_size, int):
            raise TypeError("block_size must be an integer.")

        if block_size < 3 or block_size % 2 == 0:
            raise ValueError(
                "block_size must be an odd integer >= 3."
            )

        if not isinstance(c, int):
            raise TypeError("c must be an integer.")

        if gray.shape[0] < block_size or gray.shape[1] < block_size:
            raise ValueError(
                "Image dimensions must be at least block_size."
            )

        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            c
        )

        return binary
