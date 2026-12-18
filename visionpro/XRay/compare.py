
from .xray_pipeline1 import pipeline1
from .xray_pipeline2 import pipeline2
from .xray_pipeline3 import pipeline3


def compare_pipelines(img):
    """
    Run all three X-ray enhancement pipelines.

    Returns:
        dict: Enhanced images from Pipeline 1, 2, and 3.
    """

    return {
        "Pipeline 1": pipeline1(img),
        "Pipeline 2": pipeline2(img),
        "Pipeline 3": pipeline3(img),
    }
