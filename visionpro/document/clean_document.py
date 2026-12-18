
import cv2
import numpy as np

from visionpro.document.shadow_removal import ShadowRemover
from visionpro.document.denoise import DocumentDenoiser
from visionpro.document.binarization import DocumentBinarizer


class DocumentCleaner:
    """
    Document cleaning pipeline.

    Default output:
    Enhanced grayscale document.

    Optional outputs:
    - adaptive: Adaptive black-and-white thresholding.
    - otsu: Otsu black-and-white thresholding.
    """

    @staticmethod
    def process(
        image,
        kernel_size=51,
        denoise_strength=7,
        method="grayscale",
        block_size=31,
        c=5
    ):

        # Step 1: Validate input.
        if image is None:
            raise ValueError("Input image is empty.")

        if not isinstance(image, np.ndarray):
            raise TypeError("Input must be a NumPy array.")

        if image.dtype != np.uint8:
            raise TypeError("Expected uint8 image.")

        if image.size == 0:
            raise ValueError("Input image is empty.")

        # Step 2: Convert to grayscale.
        if image.ndim == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

        elif image.ndim == 2:
            gray = image.copy()

        else:
            raise ValueError(
                "Expected a BGR or grayscale image."
            )

        # Step 3: Remove uneven illumination and shadows.
        shadow_removed = ShadowRemover.remove(
            gray,
            kernel_size=kernel_size
        )

        # Step 4: Reduce noise.
        denoised = DocumentDenoiser.remove(
            shadow_removed,
            strength=denoise_strength
        )

        # Step 5: Improve local contrast gently.
        clahe = cv2.createCLAHE(
            clipLimit=1.5,
            tileGridSize=(8, 8)
        )

        enhanced = clahe.apply(denoised)

        # Step 6: Select output method.
        if method == "grayscale":
            return enhanced

        elif method == "adaptive":
            return DocumentBinarizer.adaptive(
                enhanced,
                block_size=block_size,
                c=c
            )

        elif method == "otsu":
            return DocumentBinarizer.otsu(enhanced)

        else:
            raise ValueError(
                "method must be 'grayscale', "
                "'adaptive', or 'otsu'."
            )
