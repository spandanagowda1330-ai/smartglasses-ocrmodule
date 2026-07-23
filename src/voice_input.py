"""
voice_input.py
----------------
Captures spoken audio from a microphone (PyAudio) and transcribes it to
text (Whisper). This module does ONE job only: speech -> text.

IMPORTANT SCOPE BOUNDARY (per project requirements): this module does
NOT interpret commands, does NOT run any NLP/intent logic, and does NOT
decide what action to take based on the transcribed text. It simply
returns the transcribed text string -- whatever module consumes voice
commands (e.g. an AI Assistant module) is responsible for deciding what
that text means and what to do about it.
"""

import logging
import wave
import tempfile
import os

logger = logging.getLogger(__name__)

_whisper_available = False
_whisper_model = None

try:
    import whisper
    import pyaudio

    _whisper_available = True
except Exception as e:
    logger.warning(f"Whisper/PyAudio unavailable: {e}")
    _whisper_available = False


# Audio recording settings -- 16kHz mono is what Whisper expects/was
# trained on; recording in a different format and letting Whisper's
# internal resampling handle it also works, but matching natively
# avoids an unnecessary resampling step.
_SAMPLE_RATE = 16000
_CHANNELS = 1
_CHUNK_SIZE = 1024
_FORMAT_WIDTH_BYTES = 2  # 16-bit audio


def is_voice_input_available() -> bool:
    """Whether Whisper and PyAudio both loaded successfully."""
    return _whisper_available


def _load_model(model_size: str = "base"):
    """
    Lazily load the Whisper model (only once, reused across calls).

    Parameters
    ----------
    model_size : str
        One of "tiny", "base", "small", "medium", "large". Smaller
        models are faster but less accurate -- "base" is a reasonable
        default for short voice commands on modest hardware (e.g. a
        Raspberry Pi). "tiny" is worth trying if latency is too high.
    """
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = whisper.load_model(model_size)
    return _whisper_model


def record_audio(duration_seconds: float = 4.0) -> str:
    """
    Record audio from the default microphone for a fixed duration and
    save it to a temporary WAV file.

    Parameters
    ----------
    duration_seconds : float
        How long to record, in seconds. A fixed duration is the
        simplest approach for a first version -- a more advanced
        version could instead detect when the user stops speaking
        (voice activity detection) rather than always recording a
        fixed length, as a future improvement.

    Returns
    -------
    str
        Path to the temporary WAV file containing the recording.
    """
    audio = pyaudio.PyAudio()
    stream = audio.open(
        format=audio.get_format_from_width(_FORMAT_WIDTH_BYTES),
        channels=_CHANNELS,
        rate=_SAMPLE_RATE,
        input=True,
        frames_per_buffer=_CHUNK_SIZE,
    )

    logger.info(f"Recording for {duration_seconds} seconds...")
    frames = []
    num_chunks = int(_SAMPLE_RATE / _CHUNK_SIZE * duration_seconds)
    for _ in range(num_chunks):
        data = stream.read(_CHUNK_SIZE, exception_on_overflow=False)
        frames.append(data)

    stream.stop_stream()
    stream.close()
    audio.terminate()

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    with wave.open(temp_file.name, "wb") as wf:
        wf.setnchannels(_CHANNELS)
        wf.setsampwidth(_FORMAT_WIDTH_BYTES)
        wf.setframerate(_SAMPLE_RATE)
        wf.writeframes(b"".join(frames))

    return temp_file.name


def listen_for_command(duration_seconds: float = 4.0, model_size: str = "base") -> str:
    """
    Full voice-command capture: record from mic -> transcribe with
    Whisper -> return plain text. This is the ONLY function other
    modules need to call.

    Returns
    -------
    str
        The transcribed text, or an empty string if voice input is
        unavailable (Whisper/PyAudio not installed) or nothing
        intelligible was captured.
    """
    if not _whisper_available:
        logger.warning("Voice input requested but Whisper/PyAudio unavailable.")
        return ""

    audio_path = record_audio(duration_seconds)

    try:
        model = _load_model(model_size)
        result = model.transcribe(audio_path)
        return result.get("text", "").strip()
    except Exception as e:
        logger.error(f"Whisper transcription failed: {e}")
        return ""
    finally:
        # Clean up the temporary recording file regardless of outcome.
        if os.path.exists(audio_path):
            os.remove(audio_path)


if __name__ == "__main__":
    print("Listening for a voice command (4 seconds)...")
    text = listen_for_command()
    print(f"\nTranscribed text: {text if text else '(nothing captured)'}")
