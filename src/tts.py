"""
tts.py
-------
PLACEHOLDER MODULE -- this is a stub standing in for Member 1/5's actual
Text-to-Speech module, which is outside the OCR module's scope.

Same idea as translation.py: this defines the CONTRACT
(`speak(text) -> None`) the real TTS module should follow, so you can
test/demo the full pipeline right now, and swap in the real
implementation later without touching any other file.
"""

import logging

logger = logging.getLogger(__name__)


def speak(text: str) -> None:
    """
    Stub TTS function. Currently just prints/logs what WOULD be spoken.

    Replace this function's body with a real TTS call (e.g. pyttsx3,
    Google TTS, or an embedded TTS engine on the Raspberry Pi) once
    Member 1/5's module is ready. Keep the same input type (str) so
    nothing else in the pipeline needs to change.
    """
    if not text:
        logger.info("[TTS STUB] Nothing to speak (empty text).")
        return

    logger.info(f"[TTS STUB] Would speak aloud: {text}")
