
import numpy as np
import cv2


class ImageAnalyzer:
    """
    Analyzes image characteristics to determine enhancement needs.
    Supports BGR color images and Grayscale images.
    """

    DARK_THRESH = 80
    BRIGHT_THRESH = 180
    LOW_CONTRAST_THRESH = 35

    @staticmethod
    def extract_features(img):

        # 1. Validate input
        if img is None:
            raise ValueError("Input image is empty.")

        if not isinstance(img, np.ndarray):
            raise TypeError("Input must be a NumPy array.")

        # 2. Convert to grayscale for analysis
        if img.ndim == 3 and img.shape[2] == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        elif img.ndim == 2:
            gray = img

        else:
            raise ValueError(
                "Expected a BGR or Grayscale image."
            )

        if gray.dtype != np.uint8:
            raise TypeError("Expected uint8 image.")

        if gray.size == 0:
            raise ValueError("Input image is empty.")

        # 3. Calculate brightness features
        f = gray.astype(np.float64)

        mean_brightness = float(np.mean(f))
        std_brightness = float(np.std(f))

        p5, p50, p95 = np.percentile(
            gray, [5, 50, 95]
        )

        histogram_spread = float(p95 - p5)

        # 4. Calculate histogram entropy
        hist, _ = np.histogram(
            gray.ravel(),
            bins=256,
            range=(0, 256),
            density=True
        )

        hist = hist[hist > 0]

        entropy = float(
            -np.sum(hist * np.log2(hist))
        )

        # 5. Calculate sharpness
        sharpness = float(
            cv2.Laplacian(gray, cv2.CV_64F).var()
        )

        # 6. Calculate dark and bright pixel ratios
        dark_ratio = float(np.mean(gray < 60))
        bright_ratio = float(np.mean(gray > 200))

        # 7. Detect extreme shadows and highlights
        shadow_clip_ratio = float(
            np.mean(gray <= 5)
        )

        highlight_clip_ratio = float(
            np.mean(gray >= 250)
        )

        return {
            "mean_brightness": mean_brightness,
            "std_brightness": std_brightness,
            "entropy": entropy,
            "sharpness": sharpness,
            "histogram_spread": histogram_spread,
            "p5": float(p5),
            "p50": float(p50),
            "p95": float(p95),
            "dark_ratio": dark_ratio,
            "bright_ratio": bright_ratio,
            "shadow_clip_ratio": shadow_clip_ratio,
            "highlight_clip_ratio": highlight_clip_ratio,
        }

    @classmethod
    def classify(cls, features):

        mean_b = features["mean_brightness"]
        std_b = features["std_brightness"]

        dark_ratio = features["dark_ratio"]
        bright_ratio = features["bright_ratio"]

        p50 = features["p50"]
        p95 = features["p95"]

        # 1. Detect dark images
        if (
            mean_b < cls.DARK_THRESH
            or (p50 < 90 and dark_ratio > 0.35)
        ):
            return (
                "DARK",
                f"Dark image (mean={mean_b:.1f})"
            )

        # 2. Detect over-bright images
        elif (
            mean_b > cls.BRIGHT_THRESH
            and (bright_ratio > 0.35 or p95 > 230)
        ):
            return (
                "BRIGHT",
                f"Over-bright image (mean={mean_b:.1f})"
            )

        # 3. Detect low-contrast images
        elif (
            std_b < cls.LOW_CONTRAST_THRESH
            or features["histogram_spread"] < 60
        ):
            return (
                "LOW_CONTRAST",
                f"Low contrast (std={std_b:.1f})"
            )

        # 4. Normal image
        else:
            return (
                "NORMAL",
                f"Normal image (mean={mean_b:.1f}, std={std_b:.1f})"
            )

    @classmethod
    def analyze(cls, img):
        """Extract image features and classify the image."""

        features = cls.extract_features(img)

        condition, description = cls.classify(features)

        return features, condition, description


    @classmethod
    def assess_quality(cls, features):
        """
        Assess image quality using extracted features.
        This method provides warnings without modifying the image.
        """

        condition, _ = cls.classify(features)

        highlight_clip = features["highlight_clip_ratio"]
        shadow_clip = features["shadow_clip_ratio"]
        sharpness = features["sharpness"]

        warnings = []

        # 1. Exposure assessment
        if condition == "BRIGHT":
            warnings.append("Potential overexposure")

        elif condition == "DARK":
            warnings.append("Potential underexposure")

        # 2. Highlight clipping
        if highlight_clip >= 0.05:
            warnings.append("Significant highlight clipping")

        # 3. Shadow clipping
        if shadow_clip >= 0.05:
            warnings.append("Significant shadow clipping")

        # 4. Contrast assessment
        if condition == "LOW_CONTRAST":
            warnings.append("Low contrast")

        return {
            "quality_status": "WARNING" if warnings else "GOOD",
            "warnings": warnings,
            "highlight_clipping": highlight_clip,
            "shadow_clipping": shadow_clip,
            "sharpness_score": sharpness,
        }
