
import cv2
import numpy as np
from skimage.filters import unsharp_mask


def _validate_image(img):
    if img is None:
        raise ValueError("Input image is empty.")

    if not isinstance(img, np.ndarray):
        raise TypeError("Input must be a NumPy array.")

    if img.dtype != np.uint8:
        raise TypeError("Expected a uint8 image.")

    if img.size == 0:
        raise ValueError("Input image is empty.")

    if img.ndim != 2:
        raise ValueError("Expected a grayscale image.")


def pipeline1(
    img,
    radius=2.0,
    amount=1.5,
    clip_limit=2.0,
    gamma=0.85
):
    """
    Pipeline A: Unsharp Masking + CLAHE + Gamma Correction.
    """

    _validate_image(img)

    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be positive.")

    if not np.isfinite(amount) or amount < 0:
        raise ValueError("amount must be non-negative.")

    if not np.isfinite(clip_limit) or clip_limit <= 0:
        raise ValueError("clip_limit must be positive.")

    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be positive.")

    # Convert the image to the [0, 1] range.
    img_float = img.astype(np.float32) / 255.0

    # Step 1: Sharpen the image.
    sharpened = unsharp_mask(
        img_float,
        radius=float(radius),
        amount=float(amount),
        preserve_range=True
    )

    sharpened = np.clip(sharpened, 0, 1)

    sharpened_uint8 = (
        sharpened * 255
    ).astype(np.uint8)

    # Step 2: Improve local contrast.
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(8, 8)
    )

    clahe_result = clahe.apply(sharpened_uint8)

    # Step 3: Apply gamma correction.
    normalized = clahe_result.astype(np.float32) / 255.0

    corrected = np.power(normalized, gamma)

    return np.clip(
        corrected * 255, 0, 255
    ).astype(np.uint8)
