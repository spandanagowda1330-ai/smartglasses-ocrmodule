"""
ocr_handwriting.py
--------------------
A THIRD OCR engine, specifically for HANDWRITTEN text -- neither
Tesseract nor the PaddleOCR "PP-OCRv6" models used elsewhere in this
project are trained on handwriting; both are built for printed text and
will generally produce poor/garbled results on handwritten notes.

This module uses TrOCR (a transformer-based OCR model from Microsoft
Research), specifically the "trocr-base-handwritten" checkpoint, which
IS trained on real handwritten text (the IAM Handwriting Database).

IMPORTANT DESIGN NOTE -- why this is NOT wired into the always-on
ocr_router.py pipeline:
TrOCR is a transformer model that generates text token-by-token (like a
small language model), which makes it meaningfully SLOWER than
PaddleOCR/Tesseract -- often 1-3+ seconds per image on CPU, vs.
milliseconds. Running this on every webcam frame would make real-time
use impossible. Instead, this is exposed as an explicit, separate
function your integration code (or a future "handwriting mode" toggle
on the Smart Glasses, e.g. a physical button) can call when the user
specifically wants a handwritten note read, rather than running
continuously alongside the main printed-text pipeline.
"""

import logging
import numpy as np
import cv2

logger = logging.getLogger(__name__)

_trocr_processor = None
_trocr_model = None
_trocr_available = False

try:
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    from PIL import Image

    # "trocr-base-handwritten" is specifically fine-tuned on handwritten
    # text (IAM Handwriting Database), unlike the "-printed" variant.
    _MODEL_NAME = "microsoft/trocr-base-handwritten"

    _trocr_processor = TrOCRProcessor.from_pretrained(_MODEL_NAME)
    _trocr_model = VisionEncoderDecoderModel.from_pretrained(_MODEL_NAME)
    _trocr_available = True
    logger.info("TrOCR (handwriting) model loaded successfully.")
except Exception as e:
    logger.warning(f"TrOCR (handwriting) unavailable: {e}")
    _trocr_available = False


def is_handwriting_ocr_available() -> bool:
    """Whether the TrOCR handwriting model loaded successfully."""
    return _trocr_available


def extract_handwritten_text(image: np.ndarray) -> str:
    """
    Recognize handwritten text in an image using TrOCR.

    Parameters
    ----------
    image : np.ndarray
        Image in OpenCV format (BGR color or grayscale).

    Returns
    -------
    str
        The recognized text. Empty string if the model is unavailable
        or recognition fails.

    Important limitation to know for your project documentation:
    TrOCR (like most OCR models, handwriting or not) works best on a
    SINGLE LINE of text cropped fairly tightly -- it was trained on
    individual line-segmented samples from the IAM dataset, not full
    multi-paragraph pages. For a full handwritten page/note, you'll get
    much better results by first segmenting it into individual lines
    (e.g. using PaddleOCR's or Tesseract's text DETECTION step to find
    line regions, ignoring their recognition output) and running TrOCR
    on each line crop separately, then joining the results. This module
    provides the core per-image recognition function; line-segmentation
    for multi-line notes is a natural next step once you've validated
    this works on single lines.
    """
    if not _trocr_available:
        return ""

    try:
        # TrOCR expects a PIL Image in RGB order; OpenCV images are BGR.
        if len(image.shape) == 2:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        pil_image = Image.fromarray(rgb_image)

        pixel_values = _trocr_processor(pil_image, return_tensors="pt").pixel_values
        generated_ids = _trocr_model.generate(pixel_values)
        text = _trocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        return text.strip()
    except Exception as e:
        logger.error(f"TrOCR inference failed: {e}")
        return ""


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python ocr_handwriting.py <path_to_image>")
        sys.exit(1)

    img = cv2.imread(sys.argv[1])
    if img is None:
        print(f"Could not read image at path: {sys.argv[1]}")
        sys.exit(1)

    result = extract_handwritten_text(img)
    print("\n--- Handwritten Text (TrOCR) ---")
    print(result if result else "(no text found / model unavailable)")
