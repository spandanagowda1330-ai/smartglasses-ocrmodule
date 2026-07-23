"""
ocr_engine.py
--------------
Wraps Tesseract OCR so the rest of the pipeline (GPT/LLM module) only ever
has to call one clean function: extract_text(image_path) -> str.
"""

import logging
import pytesseract
import numpy as np

from preprocess import preprocess_for_ocr

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def run_tesseract(binary_image: np.ndarray) -> str:
    """
    Run Tesseract on a preprocessed (binary) image and return raw extracted text.

    Parameters
    ----------
    binary_image : np.ndarray
        A clean black-and-white image, output of preprocess_for_ocr().

    Notes on config string "--oem 3 --psm 6":
    - oem 3 : OCR Engine Mode 3 = use the newer LSTM neural-net engine
              (Tesseract's most accurate mode, default in v4/v5).
    - psm 6 : Page Segmentation Mode 6 = "Assume a single uniform block of text".
              This is a good default for signboards/labels/menus that your
              Smart Glasses will typically capture. We'll tune this per
              use-case in Section 4.
    """
    config = "--oem 3 --psm 6"
    text = pytesseract.image_to_string(binary_image, config=config)
    return text.strip()


def extract_text(image_path: str) -> str:
    """
    Full pipeline entry point: raw image path -> clean extracted text.

    This is the ONLY function other modules (GPT/LLM, integration layer)
    should ever need to call from this file.
    """
    try:
        logger.info(f"Processing image: {image_path}")
        binary_image = preprocess_for_ocr(image_path)
        text = run_tesseract(binary_image)

        if not text:
            logger.warning("No text detected in image.")
            return ""

        logger.info(f"Extracted {len(text)} characters.")
        return text

    except FileNotFoundError as e:
        logger.error(f"Image load failed: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected OCR error: {e}")
        raise


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python ocr_engine.py <path_to_image>")
        sys.exit(1)

    result = extract_text(sys.argv[1])
    print("\n--- Extracted Text ---")
    print(result if result else "(no text found)")
