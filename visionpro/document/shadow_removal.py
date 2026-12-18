
import cv2
import numpy as np


class ShadowRemover:
    """
    Removes uneven illumination and shadows from document images.
    """

    @staticmethod
    def remove(image, kernel_size=51):

        if image is None:
            raise ValueError("Input image is empty.")

        if not isinstance(image, np.ndarray):
            raise TypeError("Input must be a NumPy array.")

        if image.dtype != np.uint8:
            raise TypeError("Expected uint8 image.")

        if image.size == 0:
            raise ValueError("Input image is empty.")

        if image.ndim == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        elif image.ndim == 2:
            gray = image.copy()

        else:
            raise ValueError(
                "Expected a BGR or grayscale image."
            )

        if not isinstance(kernel_size, int):
            raise TypeError("kernel_size must be an integer.")

        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError(
                "kernel_size must be an odd integer >= 3."
            )

        # Estimate the background illumination.
        background = cv2.GaussianBlur(
            gray,
            (kernel_size, kernel_size),
            0
        )

        # Prevent division by zero.
        background = np.maximum(background, 1)

        # Correct uneven illumination.
        corrected = cv2.divide(
            gray,
            background,
            scale=255
        )

        return np.clip(
            corrected, 0, 255
        ).astype(np.uint8)
