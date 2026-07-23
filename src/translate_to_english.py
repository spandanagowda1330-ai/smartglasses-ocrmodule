"""
translate_to_english.py
--------------------------
Translates OCR-recognized text from Kannada, Hindi, Telugu, or Tamil
into English. If the text is already English, it's returned unchanged
(no translation call made -- saves time and avoids unnecessary network
dependency for the common case).

This is DISTINCT from translation.py (the stub for Member 4's optional
"translate final output into the user's preferred spoken language"
step) -- this module's job is normalizing recognized text INTO English
as part of the OCR module's own output, per the project's multilingual
requirement. Both can coexist in the full pipeline without conflict.

Uses Google Translate (via the deep-translator library) as a practical,
free option. Requires an internet connection at call time -- there is
currently no offline translation step in this module. If your Smart
Glasses need to work fully offline, an offline alternative (e.g.
Argos Translate, or a local NLLB model) would need to replace this
later -- same function signature, so nothing else would need to change.
"""

import logging

from language_utils import detect_language

logger = logging.getLogger(__name__)

# Maps our language names to the language codes Google Translate (via
# deep-translator) expects -- verified directly against the installed
# library's supported-language list.
_LANGUAGE_TO_TRANSLATE_CODE = {
    "Kannada": "kn",
    "Hindi": "hi",
    "Telugu": "te",
    "Tamil": "ta",
}

_translator_available = True
try:
    from deep_translator import GoogleTranslator
except Exception as e:
    logger.warning(f"deep-translator unavailable: {e}")
    _translator_available = False


def translate_to_english(text: str, source_language: str = None) -> str:
    """
    Translate recognized text into English.

    Parameters
    ----------
    text : str
        The OCR-recognized text.
    source_language : str, optional
        One of "English", "Kannada", "Hindi", "Telugu", "Tamil". If not
        provided, it's auto-detected from the text via language_utils.

    Returns
    -------
    str
        The English translation. If the source language is already
        English, or if translation fails/is unavailable, returns the
        ORIGINAL text unchanged (never returns empty on failure -- a
        failed translation should not silently erase what OCR read).
    """
    if not text:
        return text

    if source_language is None:
        source_language = detect_language(text)

    if source_language == "English":
        return text

    if not _translator_available:
        logger.warning(
            "Translation requested but deep-translator is unavailable -- "
            "returning original text unchanged."
        )
        return text

    translate_code = _LANGUAGE_TO_TRANSLATE_CODE.get(source_language)
    if translate_code is None:
        logger.warning(f"No translate code mapping for '{source_language}'.")
        return text

    try:
        translated = GoogleTranslator(source=translate_code, target="en").translate(text)
        return translated if translated else text
    except Exception as e:
        logger.error(f"Translation failed: {e} -- returning original text unchanged.")
        return text


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python translate_to_english.py <text>")
        sys.exit(1)

    input_text = sys.argv[1]
    detected = detect_language(input_text)
    translated = translate_to_english(input_text, detected)

    print(f"Original ({detected}): {input_text}")
    print(f"English: {translated}")
