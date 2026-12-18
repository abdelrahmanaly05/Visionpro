
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from visionpro.utils import (
    load_image,
    save_image,
    calculate_psnr,
    calculate_ssim,
    show_image,
    compare_images
)


class TestUtils(unittest.TestCase):

    def setUp(self):
        self.image = np.zeros(
            (100, 100, 3),
            dtype=np.uint8
        )

        self.image[20:80, 20:80] = (100, 150, 200)

    def test_save_and_load_image(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "test.png"

            save_image(path, self.image)
            loaded = load_image(path)

            self.assertEqual(loaded.shape, self.image.shape)
            self.assertTrue(np.array_equal(loaded, self.image))

    def test_load_grayscale(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "test.png"

            save_image(path, self.image)
            loaded = load_image(path, grayscale=True)

            self.assertEqual(loaded.ndim, 2)

    def test_save_invalid_image(self):
        with self.assertRaises(TypeError):
            save_image("test.png", [[1, 2], [3, 4]])

    def test_load_missing_image(self):
        with patch("visionpro.utils.io.cv2.imread", return_value=None):
            with self.assertRaises(ValueError):
                load_image("nonexistent_image.png")

    def test_psnr_identical_images(self):
        result = calculate_psnr(self.image, self.image)
        self.assertEqual(result, float("inf"))

    def test_ssim_identical_images(self):
        result = calculate_ssim(self.image, self.image)
        self.assertAlmostEqual(result, 1.0, places=5)

    def test_metrics_different_images(self):
        modified = self.image.copy()
        modified[50, 50] = (255, 255, 255)

        self.assertLess(
            calculate_ssim(self.image, modified),
            1.0
        )

        self.assertGreater(
            calculate_psnr(self.image, modified),
            0
        )

    def test_invalid_metric_shape(self):
        other = np.zeros((50, 50), dtype=np.uint8)

        with self.assertRaises(ValueError):
            calculate_psnr(self.image, other)

    def test_show_image(self):
        with patch("matplotlib.pyplot.show"):
            show_image(self.image, title="Test Image")

        show_image(self.image, title="Test Image")
        self.assertTrue(True)

    def test_compare_images(self):
        with patch("matplotlib.pyplot.show"):
            compare_images(self.image, self.image)

        compare_images(self.image, self.image)
        self.assertTrue(True)


if __name__ == "__main__":
    unittest.main()
