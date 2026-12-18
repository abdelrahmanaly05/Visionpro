
from io import BytesIO

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from visionpro.auto_enhancement.auto_enhance import AutoEnhancer
from visionpro.document import DocumentCleaner
from visionpro.recognition import transformed_object
from visionpro.XRay import compare_pipelines


app = FastAPI(
    title="VisionPro API",
    description="Computer vision image processing API",
    version="1.0.0",
)


def decode_image(data: bytes):
    """Decode uploaded image bytes into a BGR NumPy image."""

    image = cv2.imdecode(
        np.frombuffer(data, np.uint8),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise ValueError("The uploaded file is not a valid image.")

    return image


def encode_png(image):
    """Encode a NumPy image as PNG bytes."""

    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("Processing did not produce a valid image.")

    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    success, encoded = cv2.imencode(".png", image)

    if not success:
        raise ValueError("Could not encode the processed image.")

    return encoded.tobytes()


def image_response(image, filename="result.png"):
    return StreamingResponse(
        BytesIO(encode_png(image)),
        media_type="image/png",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"'
        },
    )


@app.get("/")
def root():
    return {
        "name": "VisionPro API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}



@app.post("/process/auto-enhancement")
async def auto_enhancement(file: UploadFile = File(...)):
    try:
        image = decode_image(await file.read())
        result = AutoEnhancer.enhance(image)

        print("\n========== AUTO ENHANCEMENT ==========")
        print("Detected condition:", result["condition"])
        print("Selected strategy:", result["strategy"])
        print("Description:", result["description"])
        print("Mean brightness:", result["features"]["mean_brightness"])
        print("Standard deviation:", result["features"]["std_brightness"])
        print("======================================\n")

        return image_response(result["enhanced"], "enhanced.png")

    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail=str(error))



@app.post("/process/document-cleaning")
async def document_cleaning(file: UploadFile = File(...)):
    try:
        image = decode_image(await file.read())
        result = DocumentCleaner.process(image)

        return image_response(result, "cleaned_document.png")

    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.post("/process/xray")
async def xray_enhancement(file: UploadFile = File(...)):
    try:
        image = decode_image(await file.read())
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        results = compare_pipelines(gray)

        # Return the first pipeline result as the downloadable image.
        return image_response(results["Pipeline 1"], "xray_enhanced.png")

    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.post("/process/object-recognition")
async def object_recognition(
    reference: UploadFile = File(...),
    target: UploadFile = File(...),
):
    try:
        reference_image = decode_image(await reference.read())
        target_image = decode_image(await target.read())

        result = transformed_object(reference_image, target_image)

        return {"result": result}

    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail=str(error))
