# ============================================================
#  CELL 5 — Enhancement Strategies
# ============================================================
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from skimage import img_as_float, img_as_ubyte
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from skimage.filters import unsharp_mask

class EnhancementStrategies:
    """
    Four enhancement strategies:
      enhance_dark        – for under-exposed / dark images
      enhance_bright      – for over-exposed / bright images
      enhance_low_contrast – for flat, low-contrast images
      enhance_normal      – standard sharpening for normal images
    """

    
    @staticmethod
    def enhance_dark(img):
        """
          nhance dark images with controlled brightness,
        balanced contrast, and color preservation.
        """

        if img is None:
            raise ValueError("Input image is empty.")

        if not isinstance(img, np.ndarray):
            raise TypeError("Input must be a NumPy array.")

        if img.dtype != np.uint8:
            raise TypeError("Expected uint8 image.")

        is_color = img.ndim == 3 and img.shape[2] == 3

        if is_color:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            lightness = lab[:, :, 0]
        elif img.ndim == 2:
            lightness = img.copy()
        else:
            raise ValueError("Expected a BGR or grayscale image.")

        # Step 1: Calculate a moderate adaptive gamma.
        mean_b = float(np.mean(lightness))

        gamma = 0.85 - (mean_b / 255.0) * 0.35
        gamma = max(0.65, min(0.90, gamma))

        # Step 2: Apply controlled brightness correction.
        lookup_table = np.array([
            ((i / 255.0) ** gamma) * 255
            for i in range(256)
        ], dtype=np.uint8)

        gamma_out = cv2.LUT(lightness, lookup_table)

        # Step 3: Improve local contrast gently.
        clahe = cv2.createCLAHE(
            clipLimit=1.3,
            tileGridSize=(8, 8)
        )

        clahe_out = clahe.apply(gamma_out)

        # Blend CLAHE with the gamma-corrected image.
        enhanced = cv2.addWeighted(
            gamma_out, 0.75,
            clahe_out, 0.25,
            0
        )

        # Step 4: Apply very mild sharpening.
        blurred = cv2.GaussianBlur(
            enhanced,
            (3, 3),
            0
        )

        sharpened = cv2.addWeighted(
            enhanced,
            1.10,
            blurred,
            -0.10,
            0
        )

        sharpened = np.clip(
            sharpened, 0, 255
        ).astype(np.uint8)

        # Step 5: Restore original colors.
        if is_color:
            lab[:, :, 0] = sharpened
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        return sharpened


    
    
    

    @staticmethod
    def enhance_bright(img):
        """
        Reduce excessive brightness using adaptive gamma
        correction and gentle local contrast enhancement.

        Supports BGR color and grayscale images.
        """

        if img is None:
            raise ValueError("Input image is empty.")

        if not isinstance(img, np.ndarray):
            raise TypeError("Input must be a NumPy array.")

        if img.dtype != np.uint8:
            raise TypeError("Expected uint8 image.")

        is_color = img.ndim == 3 and img.shape[2] == 3

        if is_color:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            lightness, a_channel, b_channel = cv2.split(lab)

        elif img.ndim == 2:
            lightness = img.copy()

        else:
            raise ValueError("Expected a BGR or grayscale image.")

        # Step 1: Analyze image brightness.
        mean_brightness = float(np.mean(lightness))
        p95 = float(np.percentile(lightness, 95))

        # Step 2: Calculate adaptive gamma.
        mean_factor = np.clip(
            (mean_brightness - 180.0) / 75.0,
            0.0,
            1.0
        )

        highlight_factor = np.clip(
            (p95 - 235.0) / 20.0,
            0.0,
            1.0
        )

        gamma = 1.25 + (0.25 * mean_factor) + (0.10 * highlight_factor)
        gamma = float(np.clip(gamma, 1.20, 1.60))

        # Step 3: Apply brightness correction.
        lookup_table = np.array([
            ((i / 255.0) ** gamma) * 255
            for i in range(256)
        ], dtype=np.uint8)

        corrected = cv2.LUT(lightness, lookup_table)

        # Step 4: Improve local contrast gently.
        clahe = cv2.createCLAHE(
            clipLimit=1.2,
            tileGridSize=(8, 8)
        )

        local_contrast = clahe.apply(corrected)

        # Blend to avoid excessive contrast.
        result = cv2.addWeighted(
            corrected, 0.85,
            local_contrast, 0.15,
            0
        )

        # Step 5: Restore original colors.
        if is_color:
            corrected_lab = cv2.merge([
                result,
                a_channel,
                b_channel
            ])

            return cv2.cvtColor(
                corrected_lab,
                cv2.COLOR_LAB2BGR
            )

        return result





    
    @staticmethod
    def enhance_low_contrast(img):
        """
        Improve low-contrast images using:
        1. Percentile-based contrast stretching.
        2. Gentle CLAHE local contrast enhancement.
        3. Mild sharpening.

        Supports BGR color and grayscale images.
        """

        if img is None:
            raise ValueError("Input image is empty.")

        if not isinstance(img, np.ndarray):
            raise TypeError("Input must be a NumPy array.")

        if img.dtype != np.uint8:
            raise TypeError("Expected uint8 image.")

        is_color = img.ndim == 3 and img.shape[2] == 3

        if is_color:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            lightness = lab[:, :, 0]
        elif img.ndim == 2:
            lightness = img.copy()
        else:
            raise ValueError("Expected a BGR or grayscale image.")

        # Step 1: Stretch the useful brightness range.
        p2, p98 = np.percentile(lightness, [2, 98])

        if p98 > p2:
            stretched = (
                (lightness.astype(np.float32) - p2)
                * (255.0 / (p98 - p2))
            )
            stretched = np.clip(stretched, 0, 255).astype(np.uint8)
        else:
            stretched = lightness.copy()

        # Step 2: Improve local contrast using CLAHE.
        clahe = cv2.createCLAHE(
            clipLimit=1.5,
            tileGridSize=(8, 8)
        )

        local_contrast = clahe.apply(stretched)

        # Blend global and local contrast.
        enhanced = cv2.addWeighted(
            stretched, 0.70,
            local_contrast, 0.30,
            0
        )

        # Step 3: Slightly increase brightness.
        enhanced = cv2.convertScaleAbs(
            enhanced,
            alpha=1.0,
            beta=10
        )

        # Step 3: Apply mild sharpening.
        blurred = cv2.GaussianBlur(
            enhanced,
            (3, 3),
            0
        )

        sharpened = cv2.addWeighted(
            enhanced,
            1.15,
            blurred,
            -0.15,
            0
        )

        sharpened = np.clip(
            sharpened, 0, 255
        ).astype(np.uint8)

        # Step 4: Restore original colors.
        if is_color:
            lab[:, :, 0] = sharpened

            return cv2.cvtColor(
                lab,
                cv2.COLOR_LAB2BGR
            )

        return sharpened


    
    
    
    @staticmethod
    def enhance_normal(img):
        """
        Normal image strategy:
        Preserve the original image when no correction is needed.

        Supports BGR color and grayscale images.
        """

        if img is None:
            raise ValueError("Input image is empty.")

        if not isinstance(img, np.ndarray):
            raise TypeError("Input must be a NumPy array.")

        if img.dtype != np.uint8:
            raise TypeError("Expected uint8 image.")

        if img.ndim == 2:
            pass
        elif img.ndim == 3 and img.shape[2] == 3:
            pass
        else:
            raise ValueError("Expected a BGR or grayscale image.")

    # No unnecessary processing for normal images.
        return img.copy()