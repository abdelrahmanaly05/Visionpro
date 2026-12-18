
import cv2
import numpy as np


class SelectiveObjectEnhancer:
    """
    Detects and enhances objects based on HSV color ranges.
    """

    COLOR_RANGES = {
        "red": [
            ((0, 120, 70), (10, 255, 255)),
            ((170, 120, 70), (179, 255, 255))
        ],
        "green": [
            ((35, 50, 50), (85, 255, 255))
        ],
        "blue": [
            ((90, 50, 50), (130, 255, 255))
        ],
        "yellow": [
            ((20, 100, 100), (35, 255, 255))
        ]
    }

    @staticmethod
    def _validate_image(image):
        if image is None:
            raise ValueError("Input image is empty.")

        if not isinstance(image, np.ndarray):
            raise TypeError("Input must be a NumPy array.")

        if image.dtype != np.uint8:
            raise TypeError("Expected uint8 image.")

        if image.size == 0:
            raise ValueError("Input image is empty.")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR image.")

    @classmethod
    def create_mask(cls, image, color="red", kernel_size=5):

        cls._validate_image(image)

        if not isinstance(kernel_size, int):
            raise TypeError("kernel_size must be an integer.")

        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(
                "kernel_size must be a positive odd integer."
            )

        if color not in cls.COLOR_RANGES:
            raise ValueError(
                f"Unsupported color: {color}. "
                f"Choose from {list(cls.COLOR_RANGES)}."
            )

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        mask = np.zeros(image.shape[:2], dtype=np.uint8)

        for lower, upper in cls.COLOR_RANGES[color]:
            current_mask = cv2.inRange(
                hsv,
                np.array(lower, dtype=np.uint8),
                np.array(upper, dtype=np.uint8)
            )

            mask = cv2.bitwise_or(mask, current_mask)

        if kernel_size > 1:
            kernel = np.ones(
                (kernel_size, kernel_size),
                dtype=np.uint8
            )

            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_OPEN,
                kernel
            )

            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_CLOSE,
                kernel
            )

        return mask

    @classmethod
    def extract_object(cls, image, color="red"):
        mask = cls.create_mask(image, color)

        extracted = cv2.bitwise_and(
            image,
            image,
            mask=mask
        )

        return extracted, mask

    @classmethod
    def enhance(cls, image, color="red", clip_limit=2.0):

        cls._validate_image(image)

        if not isinstance(clip_limit, (int, float)):
            raise TypeError("clip_limit must be numeric.")

        if not np.isfinite(clip_limit) or clip_limit <= 0:
            raise ValueError("clip_limit must be positive.")

        extracted, mask = cls.extract_object(image, color)

        lab = cv2.cvtColor(extracted, cv2.COLOR_BGR2LAB)

        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=float(clip_limit),
            tileGridSize=(8, 8)
        )

        enhanced_l = clahe.apply(l)

        enhanced_lab = cv2.merge((enhanced_l, a, b))

        enhanced_object = cv2.cvtColor(
            enhanced_lab,
            cv2.COLOR_LAB2BGR
        )

        result = image.copy()

        result[mask > 0] = enhanced_object[mask > 0]

        return result
