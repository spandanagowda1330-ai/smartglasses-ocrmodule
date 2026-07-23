"""
tts_engine.py
--------------
Real text-to-speech using pyttsx3 -- converts recognized text into
spoken audio output.

Why pyttsx3: it works fully OFFLINE (important for a Smart Glasses
device that may not always have internet), and on Windows it uses the
built-in SAPI5 speech engine, so no extra downloads or system setup are
needed beyond installing the Python package itself.

This replaces the earlier tts.py stub (which only logged what it WOULD
say) with a real, working implementation.
"""

import logging

logger = logging.getLogger(__name__)

_engine = None
_tts_available = False

try:
    import pyttsx3

    _engine = pyttsx3.init()

    # Reasonable defaults for clarity -- tune these to taste.
    _engine.setProperty("rate", 165)    # words per minute (default ~200 can feel rushed)
    _engine.setProperty("volume", 1.0)  # 0.0 to 1.0

    _tts_available = True
    logger.info("Text-to-speech engine initialized successfully.")
except Exception as e:
    logger.warning(f"Text-to-speech unavailable: {e}")
    _tts_available = False


def is_tts_available() -> bool:
    """Whether the TTS engine loaded successfully."""
    return _tts_available


def speak(text: str) -> None:
    """
    Speak the given text aloud. Blocks until speaking finishes (this is
    how pyttsx3's runAndWait() works) -- for a real-time application
    where you don't want to block the main loop while speaking, consider
    running this in a separate thread.

    Safe to call even if TTS is unavailable -- just logs a warning and
    returns instead of crashing.
    """
    if not text:
        return

    if not _tts_available:
        logger.warning(f"TTS unavailable, cannot speak: {text}")
        return

    try:
        _engine.say(text)
        _engine.runAndWait()
    except Exception as e:
        logger.error(f"TTS failed while speaking: {e}")


def set_rate(words_per_minute: int) -> None:
    """Adjust speaking speed. Default is 165 -- lower is slower/clearer."""
    if _tts_available:
        _engine.setProperty("rate", words_per_minute)


def list_available_voices() -> list:
    """
    Return available system voices (useful for picking a different
    voice, e.g. switching between male/female or different languages
    installed on the system).
    """
    if not _tts_available:
        return []
    voices = _engine.getProperty("voices")
    return [(v.id, v.name) for v in voices]


def set_voice(voice_id: str) -> None:
    """Switch to a specific voice by its ID (see list_available_voices())."""
    if _tts_available:
        _engine.setProperty("voice", voice_id)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python tts_engine.py <text to speak>")
        print("\nAvailable voices on this system:")
        for voice_id, name in list_available_voices():
            print(f"  - {name} ({voice_id})")
        sys.exit(0)

    text_to_speak = " ".join(sys.argv[1:])
    print(f"Speaking: {text_to_speak}")
    speak(text_to_speak)
    print("Done.")
