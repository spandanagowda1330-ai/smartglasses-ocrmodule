"""
translate_nllb.py
--------------------
Translation using Meta's NLLB-200 (No Language Left Behind) model, as a
higher-quality, fully OFFLINE alternative to translate_to_english.py
(which uses Google Translate and requires internet at call time).

TRADEOFFS vs. the existing Google Translate-based module (be aware of
these before deciding which to actually use by default):
- NLLB-200 is generally higher translation quality, especially for
  lower-resource languages, and works fully offline once downloaded --
  no dependency on Google's servers, no rate limits.
- BUT: the model itself is large (the "distilled-600M" variant used
  here is ~2.4GB to download) and slower per-call than an API request,
  especially on CPU (e.g. a Raspberry Pi) -- expect multiple seconds
  per translation, not milliseconds.
- For a real-time webcam pipeline, consider ONLY invoking translation
  (either this or the Google-based one) on a final "read this" trigger,
  not on every single frame -- translation doesn't need to be as fast
  as OCR itself, since it should really only run once per confirmed
  reading, not continuously.
"""

import logging

logger = logging.getLogger(__name__)

_MODEL_NAME = "facebook/nllb-200-distilled-600M"

# NLLB uses FLORES-200 language codes, not simple ISO codes -- mapping
# our 5 supported languages to the exact codes this model expects.
_LANGUAGE_TO_NLLB_CODE = {
    "English": "eng_Latn",
    "Kannada": "kan_Knda",
    "Hindi": "hin_Deva",
    "Telugu": "tel_Telu",
    "Tamil": "tam_Taml",
}

_tokenizer = None
_model = None
_available = False

try:
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    _tokenizer = AutoTokenizer.from_pretrained(_MODEL_NAME)
    _model = AutoModelForSeq2SeqLM.from_pretrained(_MODEL_NAME)
    _available = True
    logger.info("NLLB-200 translation model loaded successfully.")
except Exception as e:
    logger.warning(f"NLLB-200 unavailable: {e}")
    _available = False


def is_nllb_available() -> bool:
    """Whether the NLLB-200 model loaded successfully."""
    return _available


def translate_with_nllb(text: str, source_language: str, target_language: str = "English") -> str:
    """
    Translate text using NLLB-200.

    Parameters
    ----------
    text : str
    source_language : str
        One of "English", "Kannada", "Hindi", "Telugu", "Tamil".
    target_language : str
        Defaults to "English" (matches this project's main requirement:
        translate recognized Indic-language text into English), but any
        of the 5 supported languages can be used as the target too.

    Returns
    -------
    str
        The translated text. Returns the ORIGINAL text unchanged if
        NLLB is unavailable or translation fails -- never silently
        erases what OCR read (same safety principle as
        translate_to_english.py).
    """
    if not text:
        return text

    if source_language == target_language:
        return text

    if not _available:
        logger.warning("NLLB-200 requested but unavailable -- returning original text.")
        return text

    src_code = _LANGUAGE_TO_NLLB_CODE.get(source_language)
    tgt_code = _LANGUAGE_TO_NLLB_CODE.get(target_language)

    if src_code is None or tgt_code is None:
        logger.warning(
            f"No NLLB code mapping for '{source_language}' -> '{target_language}'."
        )
        return text

    try:
        _tokenizer.src_lang = src_code
        inputs = _tokenizer(text, return_tensors="pt")
        target_token_id = _tokenizer.convert_tokens_to_ids(tgt_code)

        generated_tokens = _model.generate(
            **inputs, forced_bos_token_id=target_token_id
        )
        translated = _tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
        return translated if translated else text
    except Exception as e:
        logger.error(f"NLLB translation failed: {e} -- returning original text unchanged.")
        return text


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("Usage: python translate_nllb.py <text> <source_language>")
        print("source_language: English, Kannada, Hindi, Telugu, or Tamil")
        sys.exit(1)

    input_text = sys.argv[1]
    source_lang = sys.argv[2]
    result = translate_with_nllb(input_text, source_lang, "English")

    print(f"Original ({source_lang}): {input_text}")
    print(f"English: {result}")
