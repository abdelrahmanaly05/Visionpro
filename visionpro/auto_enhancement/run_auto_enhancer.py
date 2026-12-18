
import cv2

from visionpro.auto_enhancement.auto_enhance import AutoEnhancer


# 1. Load original image in BGR format
image = cv2.imread(
    "visionpro/auto_enhancement/test_image.JPG"
)

if image is None:
    raise FileNotFoundError("Test image was not found!")

print("Original image shape:", image.shape)
print("Original image type:", image.dtype)


# 2. Run the complete enhancement pipeline
results = AutoEnhancer.enhance(image)


# 3. Print the results
print("\n========== AUTO ENHANCEMENT RESULTS ==========")

print("Condition:", results["condition"])
print("Description:", results["description"])
print("Selected Strategy:", results["strategy"])

print("\nImage Information:")
print("Original shape:", results["original"].shape)
print("Enhanced shape:", results["enhanced"].shape)
print("Enhanced data type:", results["enhanced"].dtype)

print("\nEvaluation Metrics:")
print("PSNR:", results["psnr"])
print("SSIM:", results["ssim"])

print("\nQuality Assessment:")
print("Status:", results["quality"]["quality_status"])
print("Warnings:", results["quality"]["warnings"])


# 4. Save original and enhanced images
cv2.imwrite("original_image.jpg", results["original"])
cv2.imwrite("enhanced_image.jpg", results["enhanced"])

print("\nImages saved successfully!")
print("\n==============================================")
