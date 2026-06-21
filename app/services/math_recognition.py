from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
from pix2tex.cli import LatexOCR

model = LatexOCR()


def preprocess_math_image(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        gray = img
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(
        gray,
        150,
        255,
        cv2.THRESH_BINARY_INV,
    )

    kernel = np.ones((2, 2), np.uint8)
    processed = cv2.erode(thresh, kernel, iterations=1)
    return processed


def recognize_math(crop: np.ndarray) -> str:
    try:
        # Add padding to preserve context around symbols.
        pad = 10
        crop = cv2.copyMakeBorder(
            crop,
            pad,
            pad,
            pad,
            pad,
            borderType=cv2.BORDER_CONSTANT,
            value=(255, 255, 255),
        )

        # Preprocess + normalize size with preserved aspect ratio.
        crop = preprocess_math_image(crop)
        h, w = crop.shape[:2]
        if h == 0 or w == 0:
            return "[unrecognized equation]"
        scale = 384 / max(h, w)
        crop = cv2.resize(
            crop,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )

        # Simple invalid/noise guard.
        if np.mean(crop) < 5:
            return "[invalid math]"

        # Convert preprocessed crop to PIL
        image = Image.fromarray(crop).convert("RGB")

        # Multi-pass inference (normal + inverted image).
        latex1 = model(image)
        inverted = cv2.bitwise_not(crop)
        image_inv = Image.fromarray(inverted).convert("RGB")
        latex2 = model(image_inv)
        latex = latex1 if len(latex1) < len(latex2) else latex2

        # Clean output (spacing only; do not alter symbols or structure)
        latex = latex.replace(r"\ ", "")
        while "  " in latex:
            latex = latex.replace("  ", " ")
        latex = latex.strip()

        if len(latex) > 100:
            return "[uncertain prediction]"

        # Handle empty case
        if latex == "":
            return "[unrecognized equation]"

        return latex

    except Exception:
        return "[unrecognized equation]"
