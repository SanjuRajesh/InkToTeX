from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

_MODEL_NAME = "microsoft/trocr-base-handwritten"
_processor: TrOCRProcessor | None = None
_model: VisionEncoderDecoderModel | None = None


def _load_model() -> tuple[TrOCRProcessor, VisionEncoderDecoderModel]:
    global _processor, _model

    if _processor is None:
        _processor = TrOCRProcessor.from_pretrained(_MODEL_NAME)
    if _model is None:
        _model = VisionEncoderDecoderModel.from_pretrained(_MODEL_NAME)
        _model.eval()

    return _processor, _model


def recognize_text(image_crop: np.ndarray) -> str:
    """Recognize handwritten text from an image crop with TrOCR."""
    if image_crop.size == 0:
        return ""

    processor, model = _load_model()

    rgb_image = cvt_to_rgb(image_crop)
    pixel_values = processor(images=rgb_image, return_tensors="pt").pixel_values

    with torch.no_grad():
        generated_ids = model.generate(pixel_values)

    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return text.strip()


def cvt_to_rgb(image: np.ndarray) -> Image.Image:
    """Convert OpenCV image crop to PIL RGB image."""
    if image.ndim == 2:
        return Image.fromarray(image).convert("RGB")
    # OpenCV uses BGR channel order.
    return Image.fromarray(image[:, :, ::-1]).convert("RGB")
