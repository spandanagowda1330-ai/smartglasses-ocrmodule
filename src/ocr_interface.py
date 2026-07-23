"""
ocr_interface.py
------------------
The single, clean entry point for the OCR module, per project spec:

    process_frame(image) -> {
        "original_text": ...,
        "original_language": ...,
        "english_translation": ...,
        "confidence": ...,
        "bounding_boxes": ...,
    }

This is what the next module (Text-to-Speech / AI Assistant) should
import and call. It hides every internal detail (which OCR engine ran,
whether Tesseract fallback triggered) behind this one stable JSON shape.

DECISION NOTE -- SIMPLIFIED TO ENGLISH-ONLY:
This module previously attempted full multilingual support (English,
Kannada, Hindi, Telugu, Tamil), trying multiple PaddleOCR language
models per image. Through extensive real-world testing, that path
proved fragile: heavy memory usage from multiple deep-learning models,
long per-image runtimes (multiple minutes trying all 5 languages), and
several subtle accuracy edge cases (e.g. wrong-language models
producing confident-looking garbage, stray misrecognized characters
falsely matching a script's Unicode range).

Given the priority is now maximum RELIABILITY and ACCURACY for English
specifically, this module now uses ONLY the English PaddleOCR model,
with Tesseract as fallback. Multilingual support code still exists
(ocr_paddle_multilingual.py, language_utils.py, translate_to_english.py)
if needed again later -- nothing was deleted, just not used here.

Pipeline inside process_frame():
    image
      -> resize_for_ocr (preprocess.py)
      -> PaddleOCR (English only, via ocr_paddle_multilingual.py's
         single-language path -- reused here because it's the one that
         extracts real bounding boxes, unlike ocr_router.py's Tesseract-
         oriented wrapper)
      -> Tesseract fallback (multi-strategy: grayscale / contrast+
         sharpen / adaptive threshold, whichever scores highest) if
         PaddleOCR is unavailable or confidence is too low. Tesseract
         fallback does not produce per-line bounding boxes currently,
         so "bounding_boxes" will be an empty list when this path is used.
"""

import logging
import cv2
import numpy as np

from preprocess import resize_for_ocr
from deskew import deskew_color
from ocr_paddle_multilingual import extract_multilingual
from multi_strategy_ocr import extract_text_best_of_from_array

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Below this confidence, we don't trust PaddleOCR's English result and
# fall back to Tesseract instead.
PADDLE_CONFIDENCE_THRESHOLD = 0.5


def process_frame(image, verbose: bool = False) -> dict:
    """
    Main OCR module interface. Accepts a file path or an already-loaded
    image array (e.g. a live webcam frame), returns the required JSON
    shape.

    Parameters
    ----------
    image : str or np.ndarray
    verbose : bool
        If True, logs each pipeline stage's outcome.

    Returns
    -------
    dict with keys:
        "original_text"      : str   -- exactly as recognized, unmodified
        "original_language"  : str   -- always "English" in this version
        "english_translation": str   -- always identical to original_text
                                        (no translation needed for English)
        "confidence"         : float -- 0.0-1.0
        "bounding_boxes"     : list  -- one box (list of [x,y] points) per
                                        detected text line from PaddleOCR;
                                        empty list if Tesseract fallback
                                        was used instead
    """
    if isinstance(image, str):
        loaded = cv2.imread(image)
        if loaded is None:
            raise FileNotFoundError(f"Could not read image at path: {image}")
        image_array = loaded
    else:
        image_array = image

    straightened = deskew_color(image_array)
    resized = resize_for_ocr(straightened)

    # --- Step 1: PaddleOCR (English, primary) ---
    paddle_result = extract_multilingual(resized, languages=["English"])

    if paddle_result["text"] and paddle_result["confidence"] >= PADDLE_CONFIDENCE_THRESHOLD:
        original_text = paddle_result["text"]
        confidence = paddle_result["confidence"]
        bounding_boxes = paddle_result["boxes"]
        if verbose:
            logger.info(
                f"Using PaddleOCR (English) result (confidence={confidence:.2f})"
            )
    else:
        # --- Step 2: Tesseract fallback ---
        if verbose:
            logger.info(
                f"PaddleOCR confidence too low "
                f"({paddle_result['confidence']:.2f}) -- falling back to Tesseract."
            )
        tess_confidence, tess_text, strategy = extract_text_best_of_from_array(
            resized, verbose=verbose
        )
        original_text = tess_text
        confidence = tess_confidence
        bounding_boxes = []  # Tesseract fallback doesn't produce polygon boxes

    return {
        "original_text": original_text,
        "original_language": "English",
        "english_translation": original_text,
        "confidence": confidence,
        "bounding_boxes": bounding_boxes,
    }


if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) != 2:
        print("Usage: python ocr_interface.py <path_to_image>")
        sys.exit(1)

    result = process_frame(sys.argv[1], verbose=True)
    print("\n--- process_frame() JSON output ---")
    print(json.dumps(result, ensure_ascii=False, indent=2))
