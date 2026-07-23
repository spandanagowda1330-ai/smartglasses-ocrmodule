"""
ocr_paddle.py
--------------
Wraps PaddleOCR as the PRIMARY OCR engine for the Smart Glasses pipeline.

Why PaddleOCR as primary: unlike Tesseract (a classical, pattern-matching
OCR engine originally built for scanned documents), PaddleOCR uses a
deep-learning text DETECTOR + RECOGNIZER pair. This means it can find
text regions inside cluttered, real-world photos on its own (signs at an
angle, labels on curved bottles, text against busy backgrounds) without
needing us to hand-tune preprocessing for every scenario -- something we
had to do carefully and repeatedly for Tesseract in this project.

Design notes:
- The model is loaded ONCE at import time (module-level singleton), not
  per-call. Loading a deep learning model takes 1-3+ seconds; doing that
  on every frame would make real-time webcam use impossible.
- Heavy sub-stages (document orientation classification, document
  unwarping) are disabled by default -- they add latency and are meant
  for scanned document pipelines, not quick webcam snapshots. Our own
  deskew.py / page_crop.py already handle rotation/cropping for our
  use case.
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)

_paddle_ocr_instance = None
_paddle_available = False

try:
    from paddleocr import PaddleOCR
    _paddle_ocr_instance = PaddleOCR(
        lang="en",
        use_doc_orientation_classify=True,   # re-enabled: rotates the WHOLE
                                              # image upright before detection,
                                              # which fixes not just individual
                                              # line readability but also
                                              # overall line ORDER on images
                                              # that are fully upside-down/
                                              # rotated 90/180/270 degrees.
                                              # Our own deskew.py only corrects
                                              # small tilts (<45 degrees), so
                                              # this complements it for the
                                              # extreme-rotation case.
        use_doc_unwarping=False,             # we already page-crop ourselves
        use_textline_orientation=True,       # detects/corrects individual
                                              # line rotation
        enable_mkldnn=False,                 # see note below
    )
    # Why enable_mkldnn=False: MKL-DNN (oneDNN) is an Intel CPU acceleration
    # library PaddlePaddle uses by default. On some Windows CPU
    # configurations, PaddlePaddle 3.x's newer "PIR" execution engine has a
    # known bug interacting with oneDNN ops (raises "Unimplemented:
    # ConvertPirAttribute2RuntimeAttribute not support ..."). Disabling
    # MKL-DNN falls back to a slower but stable plain CPU execution path.
    # If you upgrade paddlepaddle in the future and this bug gets fixed
    # upstream, you can try removing this flag to regain the speed benefit.
    _paddle_available = True
    logger.info("PaddleOCR initialized successfully.")
except Exception as e:
    # Import or model-download failure (e.g. no internet on first run,
    # missing dependency, unsupported platform). We do NOT crash the
    # whole application here -- ocr_router.py will detect
    # `is_paddle_available() == False` and use Tesseract only.
    logger.warning(f"PaddleOCR unavailable, will rely on Tesseract fallback: {e}")
    _paddle_available = False


def is_paddle_available() -> bool:
    """Whether PaddleOCR loaded successfully and can be used."""
    return _paddle_available


def extract_text_paddle(image: np.ndarray) -> tuple:
    """
    Run PaddleOCR on an image (BGR or grayscale NumPy array, OpenCV format).

    Parameters
    ----------
    image : np.ndarray
        Image straight from OpenCV (cv2.imread or a webcam frame). Can be
        color (BGR) or grayscale -- PaddleOCR handles both.

    Returns
    -------
    tuple (confidence: float, text: str)
        confidence is the average recognition confidence (0.0-1.0) across
        all detected text lines. text is the recognized text, lines
        joined with newlines, in top-to-bottom reading order as detected.
        Returns (0.0, "") if PaddleOCR is unavailable or finds no text.
    """
    if not _paddle_available:
        return 0.0, ""

    try:
        results = _paddle_ocr_instance.predict(image)
    except Exception as e:
        logger.error(f"PaddleOCR inference failed: {e}")
        return 0.0, ""

    if not results:
        return 0.0, ""

    # predict() returns one result object per input image; we only ever
    # pass a single image, so take the first (only) result.
    res = results[0]
    texts = res.get("rec_texts", [])
    scores = res.get("rec_scores", [])

    if not texts:
        return 0.0, ""

    avg_confidence = float(sum(scores) / len(scores)) if scores else 0.0
    full_text = "\n".join(texts)

    return avg_confidence, full_text
