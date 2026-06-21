from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.services.latex_generator import generate_latex
from app.services.layout import classify_region_content, detect_regions
from app.services.math_recognition import recognize_math
from app.services.ocr import recognize_text
from app.services.preprocessing import preprocess_image
from app.services.utils import sort_regions

router = APIRouter()

# Matches math_recognition fallback when inference fails (confidence only).
_MATH_FALLBACK_CONTENT = "3 + 2 = 5"


def _region_confidence(region_type: str, content: str) -> float:
    if region_type == "text":
        return 0.85
    if region_type == "math":
        if content.strip() == _MATH_FALLBACK_CONTENT:
            return 0.50
        return 0.80
    return 0.85


@router.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    raw_bytes = await file.read()
    np_buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image data.")

    processed = preprocess_image(image)
    regions = detect_regions(processed)
    ordered_regions = sort_regions(regions)

    regions_with_content: list[dict[str, Any]] = []
    for region in ordered_regions:
        x, y, w, h = region["box"]
        crop = image[y : y + h, x : x + w]
        ocr_text = recognize_text(crop)
        region_type = classify_region_content(ocr_text)
        if region_type == "math":
            content = recognize_math(crop)
        else:
            content = ocr_text

        confidence = _region_confidence(region_type, content)
        regions_with_content.append(
            {
                "box": [x, y, w, h],
                "type": region_type,
                "content": content,
                "confidence": confidence,
            }
        )

    latex = generate_latex(regions_with_content)
    return {"latex": latex, "regions": regions_with_content}
