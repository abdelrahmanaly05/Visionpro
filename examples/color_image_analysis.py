from pathlib import Path

import cv2

from visionpro.auto_enhancement.analyzer import ImageAnalyzer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_PATH = (
    PROJECT_ROOT
    / "Test_Images"
    / "auto_enhancement"
    / "bright"
    / "karsten-wurth-7BjhtdogU3A-unsplash.jpg"
)

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Test image not found: {IMAGE_PATH}")

print("Original image shape:", image.shape)
print("Original image type:", image.dtype)

features, condition, description = ImageAnalyzer.analyze(image)

print("\n========== COLOR IMAGE ANALYSIS ==========")

for name, value in features.items():
    print(f"{name}: {value:.2f}")

print("\nCondition:", condition)
print("Description:", description)

print("\n===========================================")