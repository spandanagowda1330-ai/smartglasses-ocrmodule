"""
webcam_capture.py
-------------------
Real-time capture loop for live webcam input.

Latency design decisions (why this isn't just "run OCR every frame"):

1. FRAME SKIPPING: OCR (especially PaddleOCR's deep learning models) is
   far too slow to run on every single camera frame (a webcam captures
   ~30 frames/second; OCR inference can take several hundred ms to a
   few seconds). We only run OCR every N frames (configurable), showing
   the live camera feed smoothly in between.

2. BLUR-GATING: we reuse our own measure_blur() from preprocess.py to
   skip running OCR entirely on a frame that's obviously too blurry
   (e.g. the user's hand is still moving the glasses into position).
   This avoids wasting time on frames that would fail anyway, and
   avoids reading garbage aloud to the user.

3. DUPLICATE SUPPRESSION: if the same text was just read out loud, we
   don't repeat it every N frames while the user keeps looking at the
   same sign -- only speak when the text actually changes.

UPDATED to use ocr_interface.process_frame() -- the current, tested,
simplified English-only pipeline (PaddleOCR primary + Tesseract
fallback), rather than the earlier, more complex multi-engine pipeline.py.

This file is meant as a REFERENCE for real webcam integration -- the
exact frame-skip count and blur threshold should be tuned on your actual
target hardware (laptop webcam vs. Raspberry Pi camera have very
different performance profiles -- expect to need a LARGER frame-skip
value and/or a lighter OCR strategy on a Raspberry Pi, since PaddleOCR
inference alone can take several seconds on that hardware).
"""

import logging
import cv2

from ocr_interface import process_frame
from preprocess import measure_blur, to_grayscale
from tts_engine import speak, is_tts_available

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Only attempt OCR once every N captured frames -- balances responsiveness
# against not wasting CPU/GPU time on OCR far more often than useful.
# NOTE: given PaddleOCR takes several seconds per call on typical
# hardware (see project testing notes), a low FRAME_SKIP value won't
# actually make OCR run more often in practice -- OCR calls will simply
# queue up / the loop will feel sluggish. Consider this a MINIMUM gap,
# not a guaranteed rate.
FRAME_SKIP = 30

# Skip OCR entirely on frames blurrier than this. IMPORTANT: this value
# was originally calibrated using high-resolution PHONE camera photos
# (where sharp text scored 1600-3300+). Real testing on an actual laptop
# webcam showed a much lower typical range (11-107) even when text was
# visible -- laptop webcams are simply lower resolution/quality than
# phone cameras, so "sharp" on this same measurement scale sits much
# lower for webcam hardware. Lowered accordingly; if you find this still
# skips frames with genuinely readable text, lower it further (try 30-40)
# -- if it lets through too many truly blurry/unreadable frames, raise it.
MIN_SHARPNESS_TO_ATTEMPT_OCR = 60


def run_webcam_loop(camera_index: int = 0):
    """
    Opens the default webcam and continuously attempts OCR every
    FRAME_SKIP frames, logging newly-read text (swap the logger.info
    call for a real TTS call once Member 1/5's module is integrated).

    Press 'q' in the preview window to quit.
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera at index {camera_index}")

    frame_count = 0
    last_spoken_text = ""

    logger.info("Webcam loop started. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Failed to read frame from camera.")
                break

            cv2.imshow("Smart Glasses - Live Feed (press q to quit)", frame)
            frame_count += 1

            if frame_count % FRAME_SKIP == 0:
                gray = to_grayscale(frame)
                sharpness = measure_blur(gray)

                if sharpness < MIN_SHARPNESS_TO_ATTEMPT_OCR:
                    logger.info(
                        f"Frame too blurry (sharpness={sharpness:.0f}, "
                        f"threshold={MIN_SHARPNESS_TO_ATTEMPT_OCR}) -- skipping OCR."
                    )
                else:
                    result = process_frame(frame, verbose=False)
                    text = result["original_text"]

                    if text and text != last_spoken_text:
                        logger.info(
                            f"New text detected (confidence={result['confidence']:.2f}): {text}"
                        )
                        last_spoken_text = text
                        if is_tts_available():
                            # NOTE: speak() blocks until finished speaking
                            # (see tts_engine.py). This means the webcam
                            # feed will visibly pause while speaking --
                            # acceptable for this reference
                            # implementation, but a production version
                            # should run speak() in a separate thread so
                            # the camera preview keeps updating smoothly.
                            speak(text)
                    # If text == last_spoken_text, we intentionally do
                    # nothing -- avoids repeating the same sign over and
                    # over while the user keeps looking at it.

            if cv2.waitKey(1) & 0xFF == ord('q'):
                logger.info("Quit key pressed, stopping.")
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_webcam_loop()
