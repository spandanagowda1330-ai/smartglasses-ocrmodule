"""
multi_strategy_ocr.py
-----------------------
Instead of committing to ONE fixed preprocessing pipeline (which we did
in preprocess.py), this module runs several different preprocessing
strategies on the same image and automatically keeps whichever one
Tesseract is most confident about.

Why this matters:
Real-world Smart Glasses input varies enormously -- different lighting,
distances, angles, surfaces. No single fixed pipeline is optimal for
every case (we proved this directly: our adaptive-threshold pipeline
was great for a noisy signboard but actively hurt accuracy on a blurry
photo). Rather than guessing which strategy fits a new image, we let
Tesseract's own confidence score tell us which preprocessing worked
best, per image, automatically.

This is a real technique used in production OCR systems: run multiple
candidate pipelines, score each output, keep the best.
"""

import cv2
import numpy as np
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


from page_crop import crop_to_page
from deskew import deskew
from preprocess import (
    to_grayscale, denoise, adaptive_threshold,
    enhance_contrast, sharpen
)


def score_ocr_confidence(image: np.ndarray, config: str) -> tuple:
    """
    Run Tesseract on an image and return (average_confidence, extracted_text).

    Why average confidence: Tesseract reports a confidence (0-100) for
    each detected word. Averaging them gives a single number to compare
    across different preprocessing strategies on the SAME image -- higher
    average confidence generally means Tesseract "recognized" more
    reliable, dictionary-like shapes, which correlates with fewer errors.
    """
    data = pytesseract.image_to_data(
        image, config=config, output_type=pytesseract.Output.DICT
    )
    confidences = [int(c) for c in data["conf"] if c not in ("-1",) and int(c) >= 0]

    if not confidences:
        return 0.0, ""

    avg_confidence = sum(confidences) / len(confidences)
    text = pytesseract.image_to_string(image, config=config).strip()
    return avg_confidence, text


def generate_candidate_images(gray_image: np.ndarray) -> dict:
    """
    Produce several differently-preprocessed versions of the same image.

    Returns
    -------
    dict
        Maps a strategy name -> preprocessed image, so we can identify
        which strategy won (useful for debugging/logging).
    """
    candidates = {}

    # Strategy 1: plain grayscale, no processing at all (sometimes best
    # for already-good lighting/contrast, or ironically for blur -- see
    # our earlier experiment where less processing beat over-processing)
    candidates["grayscale_only"] = gray_image

    # Strategy 2: contrast-enhanced + sharpened (best for blurry/soft images)
    enhanced = enhance_contrast(gray_image)
    candidates["contrast_sharpen"] = sharpen(enhanced)

    # Strategy 3: denoise + adaptive threshold (best for noisy/uneven lighting)
    denoised = denoise(gray_image)
    candidates["adaptive_threshold"] = adaptive_threshold(denoised)

    return candidates


def extract_text_best_of_with_confidence(image_path: str, verbose: bool = False) -> tuple:
    """
    Same robust pipeline as extract_text_best_of(), but also returns the
    winning strategy's confidence score. Added so ocr_router.py can
    compare Tesseract's confidence directly against PaddleOCR's, to
    decide which engine's result to keep.

    Returns
    -------
    tuple (confidence: float, text: str, strategy_name: str)
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image at path: {image_path}")
    return _run_best_of_pipeline(image, verbose)


def extract_text_best_of_from_array(image: np.ndarray, verbose: bool = False) -> tuple:
    """
    Same as extract_text_best_of_with_confidence(), but takes an
    already-loaded image array directly (e.g. a live webcam frame)
    instead of a file path. Needed for real-time capture, where frames
    never touch disk.
    """
    return _run_best_of_pipeline(image, verbose)


def _run_best_of_pipeline(image: np.ndarray, verbose: bool) -> tuple:
    gray = to_grayscale(image)
    cropped = crop_to_page(gray)
    straightened = deskew(cropped)

    candidates = generate_candidate_images(straightened)

    best_score = -1.0
    best_text = ""
    best_strategy = None

    config = "--oem 3 --psm 6"
    for strategy_name, candidate_image in candidates.items():
        score, text = score_ocr_confidence(candidate_image, config)
        if verbose:
            print(f"[{strategy_name}] confidence={score:.1f}")
        if score > best_score:
            best_score = score
            best_text = text
            best_strategy = strategy_name

    if verbose:
        print(f"--> Winning strategy: {best_strategy} (confidence={best_score:.1f})")

    # Tesseract confidence is 0-100; normalize to 0-1 to match PaddleOCR's
    # scale, so ocr_router.py can compare them on equal footing.
    return (best_score / 100.0), best_text, best_strategy


def extract_text_best_of(image_path: str, verbose: bool = False) -> str:
    """
    Full robust pipeline: crop page -> deskew -> try multiple preprocessing
    strategies -> keep the highest-confidence result.

    Kept unchanged in behavior (returns just the text) for backward
    compatibility with any existing code calling this function directly.
    Internally now delegates to extract_text_best_of_with_confidence().

    Parameters
    ----------
    image_path : str
        Path to the raw input image.
    verbose : bool
        If True, prints each strategy's confidence score (useful while
        tuning/debugging -- turn off in production for speed/quiet logs).
    """
    _, text, _ = extract_text_best_of_with_confidence(image_path, verbose)
    return text


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python multi_strategy_ocr.py <path_to_image>")
        sys.exit(1)

    result = extract_text_best_of(sys.argv[1], verbose=True)
    print("\n--- Extracted Text (best strategy) ---")
    print(result if result else "(no text found)")
