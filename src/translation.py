"""
translation.py
---------------
PLACEHOLDER MODULE -- this is a stub standing in for Member 4's actual
GPT/LLM/translation module, which is outside the OCR module's scope.

Why this file exists at all: to let you test and demonstrate the FULL
pipeline (camera -> OCR -> translation -> TTS) end-to-end right now,
without waiting on the other module to be finished. The function
signature below (`translate_text`) is the CONTRACT the real module
should follow -- same input, same output shape -- so swapping this stub
out for the real implementation later requires zero changes anywhere
else in the pipeline.
"""


def translate_text(text: str, target_language: str = None) -> str:
    """
    Stub translation function.

    Parameters
    ----------
    text : str
        Text extracted by the OCR module.
    target_language : str, optional
        Language to translate into. None/omitted means "pass through
        unchanged" (translation is optional per the pipeline spec).

    Returns
    -------
    str
        The (possibly translated) text to hand off to text-to-speech.

    Replace this function's body with a call to Member 4's actual
    GPT/LLM module once it's ready. Keep the same input/output types.
    """
    if not target_language:
        return text

    # TODO (Member 4): replace with real translation/LLM call.
    return f"[STUB TRANSLATION to {target_language}]: {text}"
