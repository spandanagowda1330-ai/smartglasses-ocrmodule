"""
language_id_fasttext.py
--------------------------
Language identification using Facebook's fastText lid.176 model, as a
more robust alternative/supplement to the Unicode-script-based detection
in language_utils.py.

WHY THIS MODEL, AND WHAT PROBLEM IT SOLVES:
Our Unicode-script detection (language_utils.py) is 100% reliable for
telling Kannada/Hindi/Telugu/Tamil apart from each other and from
English -- those 4 scripts genuinely cannot be confused. But it has a
real blind spot we found through testing: it cannot tell the difference
between GENUINE English text and Latin-charset OCR GARBAGE (e.g. "Bcac",
"300C3") -- both simply "contain no Indic characters", which is the only
rule our script detector has for calling something English.

fastText's lid.176 model is different: it's a statistical model trained
on real text in 176 languages, so it can recognize actual linguistic
patterns (common letter sequences, word shapes) that real English has
and random garbage doesn't. This makes it a genuinely useful upgrade
specifically for that blind spot.

SETUP REQUIRED (not pip-installable -- a separate model file):
Download lid.176.bin (~126MB) from:
    https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin
and place it in this project, e.g. at:
    ocr_module/models/lid.176.bin
(or update MODEL_PATH below to wherever you put it).
"""

import logging
import os

logger = logging.getLogger(__name__)

# Adjust this if you put the model file somewhere else.
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "lid.176.bin")

# fastText's lid.176 outputs standard ISO 639-1 codes. This maps the
# codes for our 5 supported languages to our own language names -- any
# other code it detects (e.g. "fr", "de", "ja") falls outside our
# supported set and is handled by the caller.
_FASTTEXT_CODE_TO_LANGUAGE = {
    "en": "English",
    "kn": "Kannada",
    "hi": "Hindi",
    "te": "Telugu",
    "ta": "Tamil",
}

_model = None
_available = False

try:
    import fasttext

    # fastText prints a harmless warning about a deprecated loss
    # function on every load -- suppress it, it doesn't affect us.
    fasttext.FastText.eprint = lambda x: None

    if os.path.exists(MODEL_PATH):
        _model = fasttext.load_model(MODEL_PATH)
        _available = True
        logger.info("fastText language identification model loaded.")
    else:
        logger.warning(
            f"fastText model not found at {MODEL_PATH} -- download lid.176.bin "
            f"from https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
        )
except Exception as e:
    logger.warning(f"fastText language ID unavailable: {e}")
    _available = False


def is_fasttext_available() -> bool:
    """Whether the fastText model loaded successfully."""
    return _available


def detect_language_fasttext(text: str) -> tuple:
    """
    Detect language using fastText, restricted to our 5 supported
    languages.

    Parameters
    ----------
    text : str
        OCR-recognized text.

    Returns
    -------
    tuple (language: str or None, confidence: float)
        language is one of "English"/"Kannada"/"Hindi"/"Telugu"/"Tamil",
        or None if fastText detected a DIFFERENT language entirely (not
        one of our 5) or is unavailable -- callers should fall back to
        language_utils.detect_language() in that case, not assume English.
    """
    if not _available or not text.strip():
        return None, 0.0

    try:
        # fastText requires single-line input; OCR text can have
        # newlines (one per detected text line), so join them for this
        # classification call only (doesn't affect the actual OCR text
        # returned elsewhere).
        single_line = text.replace("\n", " ").strip()

        labels, probabilities = _model.predict(single_line, k=1)
        # Labels come back like "__label__en" -- strip the prefix.
        code = labels[0].replace("__label__", "")
        confidence = float(probabilities[0])

        language = _FASTTEXT_CODE_TO_LANGUAGE.get(code)
        return language, confidence
    except Exception as e:
        logger.error(f"fastText prediction failed: {e}")
        return None, 0.0


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python language_id_fasttext.py <text>")
        sys.exit(1)

    lang, conf = detect_language_fasttext(sys.argv[1])
    print(f"Detected: {lang} (confidence={conf:.2f})")
