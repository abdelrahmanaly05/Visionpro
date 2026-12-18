
import unittest
import numpy as np

from visionpro.XRay import (
    pipeline1,
    pipeline2,
    pipeline3,
    adaptive_gamma,
    compare_pipelines
)


class TestXRay(unittest.TestCase):

    def setUp(self):
        # Create a synthetic grayscale X-ray-like image.
        self.image = np.zeros(
            (256, 256),
            dtype=np.uint8
        )

        # Add different brightness regions and structures.
        self.image[40:210, 40:210] = 100
        self.image[80:180, 80:180] = 160
        self.image[110:150, 110:150] = 220

        # Add fine details.
        self.image[30:230:10, 30:230] = 180
        self.image[30:230, 30:230:10] = 180

    def check_output(self, result):
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.shape, self.image.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_pipeline1(self):
        result = pipeline1(self.image)
        self.check_output(result)

    def test_pipeline2(self):
        result = pipeline2(self.image)
        self.check_output(result)

    def test_pipeline3(self):
        result = pipeline3(self.image)
        self.check_output(result)

    def test_adaptive_gamma(self):
        result = adaptive_gamma(self.image)
        self.check_output(result)

    def test_compare_pipelines(self):
        results = compare_pipelines(self.image)

        self.assertEqual(
            set(results.keys()),
            {"Pipeline 1", "Pipeline 2", "Pipeline 3"}
        )

        for result in results.values():
            self.check_output(result)

    def test_invalid_image(self):
        with self.assertRaises(ValueError):
            pipeline1(None)

    def test_invalid_image_type(self):
        with self.assertRaises(TypeError):
            pipeline2([[1, 2], [3, 4]])

    def test_invalid_image_dimensions(self):
        color_image = np.zeros(
            (100, 100, 3),
            dtype=np.uint8
        )

        with self.assertRaises(ValueError):
            pipeline3(color_image)

    def test_invalid_gamma(self):
        with self.assertRaises(ValueError):
            pipeline1(self.image, gamma=0)

    def test_invalid_boost_factor(self):
        with self.assertRaises(ValueError):
            pipeline3(self.image, boost_factor=0.5)


if __name__ == "__main__":
    unittest.main()
