"""
read_aloud.py
---------------
Simple end-to-end demo: take an image, run OCR, speak the result aloud.

Usage:
    python read_aloud.py path/to/image.jpg
"""

import sys

from ocr_interface import process_frame
from tts_engine import speak, is_tts_available


def read_image_aloud(image_path: str, verbose: bool = True):
    if verbose:
        print(f"Reading: {image_path}")

    result = process_frame(image_path, verbose=verbose)
    text = result["original_text"]

    if not text:
        print("No text detected in image.")
        return

    print(f"\nRecognized text (confidence={result['confidence']:.2f}):")
    print(text)

    if not is_tts_available():
        print("\n[TTS unavailable on this system -- text shown above, not spoken]")
        return

    print("\nSpeaking...")
    speak(text)
    print("Done.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python read_aloud.py <path_to_image>")
        sys.exit(1)

    read_image_aloud(sys.argv[1])
