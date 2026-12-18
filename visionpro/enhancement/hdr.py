
import cv2
import numpy as np


class HDR:
    """
    Exposure fusion pipeline:
    1. Load images
    2. Align images using MTB
    3. Calculate exposure weights
    4. Fuse images
    5. Apply tone mapping and CLAHE

    Note: This is exposure fusion, not calibrated radiometric HDR.
    """

    def __init__(self, image_paths):
        if not isinstance(image_paths, (list, tuple)):
            raise TypeError("image_paths must be a list or tuple.")

        if len(image_paths) < 2:
            raise ValueError("At least two image paths are required.")

        self.image_paths = image_paths
        self.images = []

    def load_images(self):
        self.images = []

        for path in self.image_paths:
            if not isinstance(path, str) or not path.strip():
                raise ValueError("Every image path must be a non-empty string.")

            img = cv2.imread(path)

            if img is None:
                raise ValueError(f"Could not load image: {path}")

            self.images.append(
                cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            )

        reference_shape = self.images[0].shape

        for img in self.images[1:]:
            if img.shape != reference_shape:
                raise ValueError(
                    "All input images must have identical dimensions."
                )

        return self.images

    def align_images(self):
        if len(self.images) < 2:
            raise ValueError("Load at least two images before alignment.")

        aligner = cv2.createAlignMTB()

        aligned_images = [img.copy() for img in self.images]
        aligner.process(self.images, aligned_images)

        self.images = aligned_images

        return self.images

    @staticmethod
    def calculate_weights(img):
        if not isinstance(img, np.ndarray):
            raise TypeError("Image must be a NumPy array.")

        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("Expected a three-channel RGB image.")

        if not np.all(np.isfinite(img)):
            raise ValueError("Image contains invalid numerical values.")

        sigma = 0.4

        distances = (img - 0.5) ** 2

        weights = np.exp(
            -distances / (2 * sigma ** 2)
        ).prod(axis=2)

        return weights

    def fuse(self):
        if len(self.images) < 2:
            raise ValueError("Load at least two images before fusion.")

        images_f = [
            img.astype(np.float32) / 255.0
            for img in self.images
        ]

        h, w, _ = images_f[0].shape

        hdr_num = np.zeros((h, w, 3), dtype=np.float32)
        hdr_den = np.zeros((h, w), dtype=np.float32)

        for img in images_f:
            weights = self.calculate_weights(img)

            hdr_num += img * weights[:, :, np.newaxis]
            hdr_den += weights

        valid = hdr_den > 1e-8

        result = np.zeros_like(hdr_num)

        result[valid] = (
            hdr_num[valid] / hdr_den[valid, np.newaxis]
        )

        # Fallback for pixels where all exposure weights are negligible.
        result[~valid] = np.mean(
            np.stack(images_f, axis=0),
            axis=0
        )[~valid]

        return np.clip(result, 0.0, 1.0)

    @staticmethod
    def tone_map(hdr):
        if not isinstance(hdr, np.ndarray):
            raise TypeError("HDR input must be a NumPy array.")

        if hdr.ndim != 3 or hdr.shape[2] != 3:
            raise ValueError("Expected a three-channel RGB image.")

        if not np.all(np.isfinite(hdr)):
            raise ValueError("HDR image contains invalid values.")

        if np.any(hdr < 0) or np.any(hdr > 1):
            raise ValueError("HDR values must be between 0 and 1.")

        gamma = 2.2

        corrected = np.power(hdr, 1.0 / gamma)

        hdr_uint8 = np.clip(
            corrected * 255, 0, 255
        ).astype(np.uint8)

        lab = cv2.cvtColor(hdr_uint8, cv2.COLOR_RGB2LAB)

        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=3.0,
            tileGridSize=(8, 8)
        )

        enhanced_l = clahe.apply(l)

        enhanced = cv2.merge((enhanced_l, a, b))

        return cv2.cvtColor(
            enhanced,
            cv2.COLOR_LAB2RGB
        )

    def hdr(self):
        self.load_images()
        self.align_images()

        fused = self.fuse()

        return self.tone_map(fused)
