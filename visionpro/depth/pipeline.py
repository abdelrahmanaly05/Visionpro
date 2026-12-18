
from visionpro.depth.disparity import DisparityEstimator
from visionpro.depth.depth_map import DepthMapGenerator


class DepthPipeline:
    """
    Complete stereo depth estimation pipeline:

    Left image + Right image
             |
             v
       Disparity estimation
             |
             v
       Depth visualization
    """

    def __init__(self, num_disparities=16 * 6, block_size=15):

        self.disparity_model = DisparityEstimator(
            num_disparities=num_disparities,
            block_size=block_size
        )

        self.depth_model = DepthMapGenerator()

    def run(self, left_img, right_img):
        """
        Process a stereo image pair.

        Returns:
            disparity: Raw disparity values in pixels (float32).
            depth_map: Colorized relative-depth visualization.
        """

        disparity = self.disparity_model.compute(
            left_img,
            right_img
        )

        depth_map = self.depth_model.to_depth_map(
            disparity
        )

        return disparity, depth_map

    def run_inverse_depth(self, left_img, right_img):
        """
        Generate an inverse-disparity visualization.
        """

        disparity = self.disparity_model.compute(
            left_img,
            right_img
        )

        inverse_depth = self.depth_model.inverse_depth(
            disparity
        )

        return disparity, inverse_depth
