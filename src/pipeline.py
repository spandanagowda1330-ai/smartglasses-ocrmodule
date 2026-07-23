"""
pipeline.py
------------
Orchestrates the full chain for a single image/frame:

    image -> OCR (PaddleOCR primary, Tesseract fallback -- OR TrOCR for
    handwriting mode) -> translation (optional) -> text-to-speech

This is the file other modules (or a future integration script) should
import and call -- it hides the OCR engine choice, preprocessing, and
fallback logic behind one simple function.
"""

import logging
import cv2

from ocr_router import extract_text
from ocr_handwriting import extract_handwritten_text, is_handwriting_ocr_available
from translation import translate_text
from tts import speak

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def process_image(
    image,
    target_language: str = None,
    verbose: bool = False,
    mode: str = "printed",
) -> dict:
    """
    Run the full pipeline on a single image or frame.

    Parameters
    ----------
    image : str or np.ndarray
        File path or an already-loaded image array (e.g. webcam frame).
    target_language : str, optional
        If provided, translate the recognized text before speaking it.
    verbose : bool
        If True, logs each pipeline stage's outcome.
    mode : str
        "printed" (default): use the PaddleOCR/Tesseract pipeline --
            fast, suited for real-time webcam use on signs/labels/pages.
        "handwritten": use TrOCR instead -- slower (transformer model,
            1-3+ seconds per image on CPU), but actually trained on
            handwriting, unlike the printed-text engines. Intended for
            an explicit user action (e.g. a button press meaning "read
            this handwritten note"), NOT continuous webcam frames.

    Returns
    -------
    dict with keys: "raw_text", "translated_text", "engine", "confidence"
    Useful for logging/debugging/testing without needing to actually
    listen to audio output each time.
    """
    if mode == "handwritten":
        if isinstance(image, str):
            loaded = cv2.imread(image)
            if loaded is None:
                raise FileNotFoundError(f"Could not read image at path: {image}")
            image_array = loaded
        else:
            image_array = image

        if not is_handwriting_ocr_available():
            if verbose:
                logger.warning(
                    "Handwriting mode requested but TrOCR is unavailable "
                    "(model not downloaded / PyTorch not installed)."
                )
            return {
                "raw_text": "",
                "translated_text": "",
                "engine": "trocr (unavailable)",
                "confidence": 0.0,
            }

        raw_text = extract_handwritten_text(image_array)

        if not raw_text:
            return {
                "raw_text": "",
                "translated_text": "",
                "engine": "trocr",
                "confidence": 0.0,
            }

        translated = translate_text(raw_text, target_language)
        speak(translated)

        return {
            "raw_text": raw_text,
            "translated_text": translated,
            "engine": "trocr",
            "confidence": 1.0,  # TrOCR doesn't expose a per-call confidence score
        }

    # --- default: "printed" mode (PaddleOCR primary, Tesseract fallback) ---
    ocr_result = extract_text(image, verbose=verbose)
    raw_text = ocr_result["text"]

    if not raw_text:
        if verbose:
            logger.info("No text detected -- nothing to translate or speak.")
        return {
            "raw_text": "",
            "translated_text": "",
            "engine": ocr_result["engine"],
            "confidence": ocr_result["confidence"],
        }

    translated = translate_text(raw_text, target_language)
    speak(translated)

    return {
        "raw_text": raw_text,
        "translated_text": translated,
        "engine": ocr_result["engine"],
        "confidence": ocr_result["confidence"],
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python pipeline.py <path_to_image> [target_language] [--handwritten]")
        sys.exit(1)

    image_path = sys.argv[1]
    handwritten = "--handwritten" in sys.argv
    remaining = [a for a in sys.argv[2:] if a != "--handwritten"]
    lang = remaining[0] if remaining else None

    result = process_image(
        image_path,
        target_language=lang,
        verbose=True,
        mode="handwritten" if handwritten else "printed",
    )

    print(f"\n--- Pipeline Result (engine: {result['engine']}, "
          f"confidence: {result['confidence']:.2f}) ---")
    print("Raw OCR text:", result["raw_text"] or "(none)")
    print("Final text sent to TTS:", result["translated_text"] or "(none)")
