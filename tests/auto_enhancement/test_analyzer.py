
import unittest
import numpy as np

from visionpro.auto_enhancement.analyzer import ImageAnalyzer


class TestImageAnalyzer(unittest.TestCase):

    def setUp(self):
        """
        Create test images before each test.
        """

        self.dark_image = np.full(
            (100, 100), 40, dtype=np.uint8
        )

        self.bright_image = np.full(
            (100, 100), 240, dtype=np.uint8
        )

        self.low_contrast_image = np.full(
            (100, 100), 120, dtype=np.uint8
        )

        self.normal_image = np.tile(
            np.arange(256, dtype=np.uint8),
            (100, 1)
        )

    def test_dark_image(self):
        _, condition, _ = ImageAnalyzer.analyze(
            self.dark_image
        )
        self.assertEqual(condition, "DARK")

    def test_bright_image(self):
        _, condition, _ = ImageAnalyzer.analyze(
            self.bright_image
        )
        self.assertEqual(condition, "BRIGHT")

    def test_low_contrast_image(self):
        _, condition, _ = ImageAnalyzer.analyze(
            self.low_contrast_image
        )
        self.assertEqual(condition, "LOW_CONTRAST")

    def test_normal_image(self):
        _, condition, _ = ImageAnalyzer.analyze(
            self.normal_image
        )
        self.assertEqual(condition, "NORMAL")

    def test_bgr_color_image(self):
        color_image = np.stack(
            [self.normal_image] * 3,
            axis=-1
        )

        _, condition, _ = ImageAnalyzer.analyze(
            color_image
        )

        self.assertEqual(condition, "NORMAL")

    def test_empty_image(self):
        with self.assertRaises(ValueError):
            ImageAnalyzer.analyze(None)

    def test_wrong_data_type(self):
        invalid_image = np.zeros(
            (100, 100), dtype=np.float32
        )

        with self.assertRaises(TypeError):
            ImageAnalyzer.analyze(invalid_image)

    def test_feature_extraction(self):
        features, _, _ = ImageAnalyzer.analyze(
            self.normal_image
        )

        expected_features = [
            "mean_brightness",
            "std_brightness",
            "entropy",
            "sharpness",
            "histogram_spread",
            "p5",
            "p50",
            "p95",
            "dark_ratio",
            "bright_ratio",
            "shadow_clip_ratio",
            "highlight_clip_ratio",
        ]

        for feature in expected_features:
            self.assertIn(feature, features)


    
    def test_quality_assessment(self):
        clipped_image = np.full(
            (100, 100),
            255,
            dtype=np.uint8
        )

        features, _, _ = ImageAnalyzer.analyze(clipped_image)
        quality = ImageAnalyzer.assess_quality(features)

        self.assertEqual(quality["quality_status"], "WARNING")

        self.assertIn(
            "Potential overexposure",
            quality["warnings"]
        )




if __name__ == "__main__":
    unittest.main()
