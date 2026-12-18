
import cv2
import numpy as np

from .xray_pipeline1 import _validate_image


def pipeline2(
    img,
    lap_weight=0.7,
    sigma_color=75,
    sigma_space=75
):
    """
    Pipeline B:
    Laplacian Sharpening + Histogram Equalization
    + Bilateral Filtering.
    """

    _validate_image(img)

    if not np.isfinite(lap_weight) or lap_weight < 0:
        raise ValueError("lap_weight must be non-negative.")

    if not np.isfinite(sigma_color) or sigma_color <= 0:
        raise ValueError("sigma_color must be positive.")

    if not np.isfinite(sigma_space) or sigma_space <= 0:
        raise ValueError("sigma_space must be positive.")

    img_float = img.astype(np.float32)

    # Step 1: Laplacian sharpening.
    kernel = np.array([
        [0, -1, 0],
        [-1, 4, -1],
        [0, -1, 0]
    ], dtype=np.float32)

    laplacian = cv2.filter2D(
        img_float,
        cv2.CV_32F,
        kernel
    )

    sharpened = img_float + float(lap_weight) * laplacian

    sharpened = np.clip(
        sharpened, 0, 255
    ).astype(np.uint8)

    # Step 2: Global histogram equalization.
    equalized = cv2.equalizeHist(sharpened)

    # Step 3: Edge-preserving denoising.
    result = cv2.bilateralFilter(
        equalized,
        d=9,
        sigmaColor=float(sigma_color),
        sigmaSpace=float(sigma_space)
    )

    return result
