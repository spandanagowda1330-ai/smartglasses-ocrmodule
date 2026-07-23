"""
language_utils.py
-------------------
Identifies which of our 5 supported languages a piece of OCR-recognized
text is in: English, Kannada, Hindi, Telugu, Tamil.

Why Unicode script ranges instead of a language-detection ML library
(e.g. langdetect, fastText): Kannada, Devanagari (Hindi), Telugu, and
Tamil each use their own dedicated, NON-OVERLAPPING block of Unicode
code points -- no character used in one script appears in another. This
means we can identify which of these 4 scripts a character belongs to
with simple, deterministic range checks -- 100% accurate for THIS
specific set of languages, with effectively zero computation cost and
no extra model/dependency. A general-purpose language-detection library
would be overkill (and slower) for a fixed, small set of scripts this
distinct.

Limitation to be upfront about: this identifies the WRITING SCRIPT, not
necessarily the exact language in every possible case (e.g. Marathi and
Sanskrit also use Devanagari script, same as Hindi) -- but since your
project's supported-language set is fixed to these 5, and each maps to
exactly one script here, this distinction doesn't matter for our use case.
"""

# (start, end) inclusive Unicode code point ranges for each script.
_SCRIPT_RANGES = {
    "Kannada": (0x0C80, 0x0CFF),
    "Hindi": (0x0900, 0x097F),      # Devanagari script
    "Telugu": (0x0C00, 0x0C7F),
    "Tamil": (0x0B80, 0x0BFF),
}

# Maps our language names to the language codes PaddleOCR's `lang`
# parameter expects (verified directly from the installed paddleocr
# package's source -- see project notes).
LANGUAGE_TO_PADDLE_CODE = {
    "English": "en",
    "Kannada": "ka",
    "Hindi": "hi",
    "Telugu": "te",
    "Tamil": "ta",
}


def identify_script(char: str) -> str or None:
    """
    Return which of our 4 Indic scripts a single character belongs to,
    or None if it's not in any of them (e.g. it's Latin/English, a
    digit, or punctuation).
    """
    code_point = ord(char)
    for script_name, (lo, hi) in _SCRIPT_RANGES.items():
        if lo <= code_point <= hi:
            return script_name
    return None


def detect_language(text: str) -> str:
    """
    Detect which of our 5 supported languages a recognized text string
    is in, based on majority script of its characters.

    Parameters
    ----------
    text : str
        OCR-recognized text.

    Returns
    -------
    str
        One of: "English", "Kannada", "Hindi", "Telugu", "Tamil".
        Defaults to "English" if no Indic-script characters are found
        (i.e. the text is Latin-script/English, digits, or punctuation
        -- exactly what we want, since English needs no translation).
    """
    if not text:
        return "English"

    script_counts = {"Kannada": 0, "Hindi": 0, "Telugu": 0, "Tamil": 0}

    for char in text:
        script = identify_script(char)
        if script:
            script_counts[script] += 1

    # If we found ANY Indic-script characters, the language is whichever
    # script had the most characters (handles minor noise/typos from OCR
    # -- e.g. one stray misrecognized character from a different script
    # won't flip the overall detected language).
    best_script = max(script_counts, key=script_counts.get)
    if script_counts[best_script] > 0:
        return best_script

    return "English"
