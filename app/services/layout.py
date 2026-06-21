from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def detect_regions(image: np.ndarray | tuple[np.ndarray, np.ndarray]) -> list[dict[str, Any]]:
    """
    Detect and merge contours into line-level text regions.
    """
    if isinstance(image, tuple):
        processed_image, dilated_image = image
    else:
        processed_image = image
        dilated_image = image

    contours, _ = cv2.findContours(dilated_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    debug_image = (
        cv2.cvtColor(processed_image.copy(), cv2.COLOR_GRAY2BGR)
        if processed_image.ndim == 2
        else processed_image.copy()
    )

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        if w < 30 or h < 30:
            continue

        boxes.append((int(x), int(y), int(w), int(h)))

    boxes.sort(key=lambda box: (box[1], box[0]))
    line_threshold = 40
    lines: list[dict[str, Any]] = []

    for box in boxes:
        x, y, w, h = box
        center_y = y + h / 2
        matched = False

        for line in lines:
            if abs(center_y - line["center_y"]) <= line_threshold:
                line["boxes"].append(box)
                all_centers = [b[1] + b[3] / 2 for b in line["boxes"]]
                line["center_y"] = sum(all_centers) / len(all_centers)
                matched = True
                break

        if not matched:
            lines.append({"center_y": center_y, "boxes": [box]})

    regions: list[dict[str, Any]] = []
    for line in lines:
        line_boxes = line["boxes"]
        x_min = min(b[0] for b in line_boxes)
        y_min = min(b[1] for b in line_boxes)
        x_max = max(b[0] + b[2] for b in line_boxes)
        y_max = max(b[1] + b[3] for b in line_boxes)
        merged_box = (x_min, y_min, x_max - x_min, y_max - y_min)
        regions.append({"box": merged_box, "type": "text"})

    regions.sort(key=lambda region: (region["box"][1], region["box"][0]))

    for region in regions:
        x, y, w, h = region["box"]
        cv2.rectangle(debug_image, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imwrite("debug_output.jpg", debug_image)

    return regions


def detect_math_symbols(image_crop: np.ndarray) -> bool:
    """Detect math-like line symbols from horizontal/vertical segments."""
    if image_crop.size == 0:
        return False

    gray = cv2.cvtColor(image_crop, cv2.COLOR_BGR2GRAY) if image_crop.ndim == 3 else image_crop
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=20,
        minLineLength=10,
        maxLineGap=4,
    )

    horizontal = 0
    vertical = 0
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            dx = abs(x2 - x1)
            dy = abs(y2 - y1)
            if dy <= 2 and dx >= 8:
                horizontal += 1
            if dx <= 2 and dy >= 8:
                vertical += 1

    return horizontal >= 2 or (horizontal >= 1 and vertical >= 1)


def classify_region_content(ocr_text: str) -> str:
    """Classify OCR text by digit/letter statistics."""
    if not ocr_text:
        return "text"

    digits = sum(1 for char in ocr_text if char.isdigit())
    letters = sum(1 for char in ocr_text if char.isalpha())
    total_alnum = digits + letters
    if total_alnum == 0:
        return "text"

    digit_ratio = digits / total_alnum
    letter_ratio = letters / total_alnum

    if digit_ratio > 0.5:
        return "math"
    if digits >= 2 and letter_ratio < 0.35:
        return "math"
    return "text"
