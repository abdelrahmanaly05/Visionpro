
import cv2
import numpy as np

from .xray_pipeline1 import _validate_image


def adaptive_gamma(
    img,
    gamma_dark=0.6,
    gamma_bright=1.2
):
    """
    Apply spatially adaptive gamma correction.
    """

    _validate_image(img)

    if not np.isfinite(gamma_dark) or gamma_dark <= 0:
        raise ValueError("gamma_dark must be positive.")

    if not np.isfinite(gamma_bright) or gamma_bright <= 0:
        raise ValueError("gamma_bright must be positive.")

    img_float = img.astype(np.float32) / 255.0

    # Estimate local brightness.
    local_mean = cv2.GaussianBlur(
        img_float,
        (31, 31),
        0
    )

    # Calculate a gamma value for each pixel.
    gamma_map = (
        gamma_dark
        + (gamma_bright - gamma_dark) * local_mean
    )

    corrected = np.power(img_float, gamma_map)

    return np.clip(
        corrected * 255, 0, 255
    ).astype(np.uint8)


def pipeline3(img, boost_factor=2.5):
    """
    Pipeline C:
    High-Boost Filtering + Adaptive Gamma + Top-Hat.
    """

    _validate_image(img)

    if not np.isfinite(boost_factor) or boost_factor < 1:
        raise ValueError("boost_factor must be at least 1.")

    img_float = img.astype(np.float32)

    # Step 1: High-boost filtering.
    blurred = cv2.GaussianBlur(
        img_float,
        (9, 9),
        0
    )

    high_boost = (
        float(boost_factor) * img_float - blurred
    )

    high_boost = np.clip(
        high_boost, 0, 255
    ).astype(np.uint8)

    # Step 2: Adaptive gamma correction.
    gamma_result = adaptive_gamma(high_boost)

    # Step 3: Morphological white top-hat.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (15, 15)
    )

    top_hat = cv2.morphologyEx(
        gamma_result,
        cv2.MORPH_TOPHAT,
        kernel
    )

    result = cv2.add(gamma_result, top_hat)

    return result
