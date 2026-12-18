
import cv2
import numpy as np

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)


def _validate_images(img1, img2):
    for image in (img1, img2):
        if image is None:
            raise ValueError("Input image is empty.")

        if not isinstance(image, np.ndarray):
            raise TypeError("Inputs must be NumPy arrays.")

        if image.dtype != np.uint8:
            raise TypeError("Expected uint8 images.")

        if image.size == 0:
            raise ValueError("Input image is empty.")

        if image.ndim not in (2, 3):
            raise ValueError("Expected grayscale or color images.")

        if image.ndim == 3 and image.shape[2] != 3:
            raise ValueError("Expected three-channel BGR images.")

    if img1.shape != img2.shape:
        raise ValueError("Both images must have identical dimensions.")


def calculate_psnr(img1, img2):
    """Calculate Peak Signal-to-Noise Ratio."""

    _validate_images(img1, img2)

    if np.array_equal(img1, img2):
        return float("inf")

    return float(
        peak_signal_noise_ratio(
            img1,
            img2,
            data_range=255
        )
    )


def calculate_ssim(img1, img2):
    """Calculate Structural Similarity Index."""

    _validate_images(img1, img2)

    if img1.ndim == 3:
        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

        return float(
            structural_similarity(
                img1,
                img2,
                data_range=255,
                channel_axis=-1
            )
        )

    return float(
        structural_similarity(
            img1,
            img2,
            data_range=255
        )
    )
