
import unittest
import numpy as np

from visionpro.depth import (
    DepthPipeline,
    DisparityEstimator,
    DepthMapGenerator
)


class TestDisparityEstimator(unittest.TestCase):

    def setUp(self):
        self.estimator = DisparityEstimator()

    def test_invalid_left_image(self):
        with self.assertRaises(ValueError):
            self.estimator.compute(None, np.zeros((120, 320), dtype=np.uint8))

    def test_different_image_sizes(self):
        left = np.zeros((120, 320), dtype=np.uint8)
        right = np.zeros((120, 300), dtype=np.uint8)

        with self.assertRaises(ValueError):
            self.estimator.compute(left, right)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            DisparityEstimator(num_disparities=30)

        with self.assertRaises(ValueError):
            DisparityEstimator(block_size=4)


class TestDepthMapGenerator(unittest.TestCase):

    def setUp(self):
        self.generator = DepthMapGenerator()

    def test_color_depth_map(self):
        disparity = np.array(
            [[0, 5, 10], [0, 15, 20]],
            dtype=np.float32
        )

        result = self.generator.to_depth_map(disparity)

        self.assertEqual(result.shape, (2, 3, 3))
        self.assertEqual(result.dtype, np.uint8)

        # Invalid disparity must appear black.
        np.testing.assert_array_equal(
            result[0, 0],
            [0, 0, 0]
        )

    def test_inverse_depth(self):
        disparity = np.array(
            [[0, 5, 10], [0, 15, 20]],
            dtype=np.float32
        )

        result = self.generator.inverse_depth(disparity)

        self.assertEqual(result.shape, disparity.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result[0, 0], 0)

    def test_invalid_disparity(self):
        with self.assertRaises(ValueError):
            self.generator.to_depth_map(None)

        with self.assertRaises(ValueError):
            self.generator.to_depth_map(
                np.zeros((10, 10, 3), dtype=np.float32)
            )


class TestDepthPipeline(unittest.TestCase):

    def test_pipeline_output(self):

        np.random.seed(42)

        left = np.random.randint(
            0, 256, (120, 320), dtype=np.uint8
        )

        right = np.zeros_like(left)

        # Create a synthetic horizontal shift.
        shift = 8
        right[:, :-shift] = left[:, shift:]

        pipeline = DepthPipeline(
            num_disparities=16 * 6,
            block_size=15
        )

        disparity, depth_map = pipeline.run(left, right)

        self.assertEqual(disparity.shape, left.shape)
        self.assertEqual(disparity.dtype, np.float32)

        self.assertEqual(
            depth_map.shape,
            (120, 320, 3)
        )

        self.assertEqual(depth_map.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
