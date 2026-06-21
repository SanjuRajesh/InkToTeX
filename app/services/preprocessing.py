from __future__ import annotations

import cv2
import numpy as np


def preprocess_image(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Preprocess input image for region detection."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    processed = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15,
        10,
    )
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 3))
    dilated = cv2.dilate(processed, horizontal_kernel, iterations=1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cleaned = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel)
    dilated_cleaned = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel)
    return cleaned, dilated_cleaned
