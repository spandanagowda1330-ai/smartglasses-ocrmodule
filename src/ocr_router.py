"""
ocr_router.py
--------------
The single entry point the rest of the pipeline (translation/TTS modules)
should call. Decides, per image/frame, which OCR engine's result to use:

    1. Try PaddleOCR first (primary engine -- better real-world accuracy,
       built-in text detection handles cluttered backgrounds without
       needing hand-tuned preprocessing).
    2. If PaddleOCR is unavailable (failed to load), found no text, or
       returned low confidence, fall back to our existing, proven
       multi-strategy Tesseract pipeline.

Why confidence-based fallback (not just "try/except"): PaddleOCR can run
successfully but still produce a poor reading on a specific image (e.g.
extreme blur, unusual font) while Tesseract's preprocessing-tuned
pipeline might do better on that specific case, or vice versa. Comparing
confidence scores, rather than assuming one engine is always better,
keeps the system robust across the wide variety of images a Smart
Glasses user will capture.
"""

import logging
import numpy as np
import cv2

from ocr_paddle import is_paddle_available, extract_text_paddle
from multi_strategy_ocr import extract_text_best_of_from_array

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Below this confidence, we don't trust PaddleOCR's result and fall back
# to Tesseract instead. 0.5 (50%) is a reasonable starting point -- tune
# this against your own real test photos once you have a labeled sample set.
PADDLE_CONFIDENCE_THRESHOLD = 0.5


def extract_text(image, verbose: bool = False) -> dict:
    """
    Main OCR entry point for the rest of the pipeline.

    Parameters
    ----------
    image : str or np.ndarray
        Either a file path (str) to an image, OR an already-loaded image
        array (e.g. a live webcam frame straight from cv2.VideoCapture).
    verbose : bool
        If True, logs which engine was used and why.

    Returns
    -------
    dict with keys:
        "text"       : str   -- the recognized text (empty string if none found)
        "engine"     : str   -- "paddleocr" or "tesseract", whichever was used
        "confidence" : float -- 0.0-1.0 confidence of the returned result

    This dict shape is intentionally stable -- translation.py and tts.py
    should depend on THIS interface, not on any OCR engine's internals.
    That way, swapping/upgrading OCR engines later never breaks the rest
    of the pipeline.
    """
    if isinstance(image, str):
        loaded = cv2.imread(image)
        if loaded is None:
            raise FileNotFoundError(f"Could not read image at path: {image}")
        image_array = loaded
    else:
        image_array = image

    # --- Step 1: try PaddleOCR (primary) ---
    if is_paddle_available():
        paddle_confidence, paddle_text = extract_text_paddle(image_array)

        if paddle_text and paddle_confidence >= PADDLE_CONFIDENCE_THRESHOLD:
            if verbose:
                logger.info(
                    f"Using PaddleOCR result (confidence={paddle_confidence:.2f})"
                )
            return {
                "text": paddle_text,
                "engine": "paddleocr",
                "confidence": paddle_confidence,
            }

        if verbose:
            logger.info(
                f"PaddleOCR confidence too low or empty "
                f"(confidence={paddle_confidence:.2f}) -- falling back to Tesseract."
            )
    else:
        if verbose:
            logger.info("PaddleOCR not available -- using Tesseract directly.")

    # --- Step 2: fall back to our existing multi-strategy Tesseract pipeline ---
    tess_confidence, tess_text, strategy = extract_text_best_of_from_array(
        image_array, verbose=verbose
    )

    return {
        "text": tess_text,
        "engine": "tesseract",
        "confidence": tess_confidence,
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python ocr_router.py <path_to_image>")
        sys.exit(1)

    result = extract_text(sys.argv[1], verbose=True)
    print(f"\n--- OCR Result (engine: {result['engine']}, "
          f"confidence: {result['confidence']:.2f}) ---")
    print(result["text"] if result["text"] else "(no text found)")
