
import cv2
import numpy as np


class DocumentDenoiser:
    """
    Removes noise from document images while preserving text edges.
    """

    @staticmethod
    def remove(image, strength=10):

        if image is None:
            raise ValueError("Input image is empty.")

        if not isinstance(image, np.ndarray):
            raise TypeError("Input must be a NumPy array.")

        if image.dtype != np.uint8:
            raise TypeError("Expected uint8 image.")

        if image.size == 0:
            raise ValueError("Input image is empty.")

        if image.ndim == 2:
            gray = image.copy()

        elif image.ndim == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        else:
            raise ValueError(
                "Expected a BGR or grayscale image."
            )

        if not isinstance(strength, int):
            raise TypeError("strength must be an integer.")

        if strength < 0:
            raise ValueError("strength cannot be negative.")

        if strength == 0:
            return gray

        # Non-local Means denoising preserves many text details
        # while reducing random image noise.
        denoised = cv2.fastNlMeansDenoising(
            gray,
            None,
            h=strength,
            templateWindowSize=7,
            searchWindowSize=21
        )

        return denoised
