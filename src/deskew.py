"""
deskew.py
----------
Detects and corrects the tilt (skew) angle of text in an image.

Why this matters for Smart Glasses:
A blind user pointing a camera at a sign/page/label will rarely hold it
perfectly level. Even a 10-20 degree tilt breaks Tesseract's line
segmentation (it assumes horizontal text lines). Deskewing rotates the
image back to horizontal BEFORE OCR runs, without needing the user to
hold the camera perfectly straight.
"""

import cv2
import numpy as np


def detect_skew_angle(gray_image: np.ndarray) -> float:
    """
    Estimate the rotation angle of text in a grayscale image using
    Hough Line detection.

    Why this method (and not a simpler "bounding box around dark pixels"
    approach): real camera photos often have busy backgrounds (wood
    tables, cluttered surfaces, shadows). A naive approach that treats
    "any dark pixel" as text gets confused by all that background clutter
    and produces a meaningless angle. Hough Line Transform instead finds
    actual straight LINE SEGMENTS in the image (via edge detection) --
    text baselines produce many parallel line segments at the same angle,
    while background clutter produces scattered, inconsistent angles.
    Taking the median angle of near-horizontal lines filters out that
    noise and isolates the true text tilt.

    How it works (step by step):
    1. Canny edge detection: find all edges in the image.
    2. HoughLinesP: find straight line segments among those edges.
    3. Compute the angle of each line segment.
    4. Keep only near-horizontal lines (|angle| < 45 degrees) -- these are
       most likely text baselines, not vertical table edges or shadows.
    5. Return the MEDIAN of those angles (median, not mean, because it's
       robust to a few remaining outlier lines from background clutter).

    Returns
    -------
    float
        The angle (in degrees) the image needs to be rotated BY to
        become horizontal. Returns 0.0 if no reliable lines are found
        (e.g. a nearly blank image) -- safer than guessing.
    """
    edges = cv2.Canny(gray_image, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=100, minLineLength=100, maxLineGap=10
    )

    if lines is None:
        return 0.0

    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) < 45:  # reject near-vertical lines (not text baselines)
            angles.append(angle)

    if not angles:
        return 0.0

    return float(np.median(angles))


def deskew_color(color_image: np.ndarray) -> np.ndarray:
    """
    Same idea as deskew(), but works on a COLOR image and preserves
    color -- computes the tilt angle from a grayscale version
    internally, then applies that rotation to the original color image.

    Why this matters: PaddleOCR's models can use color information
    (not just grayscale edges) for detection/recognition, so we don't
    want to throw color away just to fix rotation. Added after finding
    a real case (a tilted book cover, ~18 degrees) where the title text
    wasn't detected at all -- deskewing first is a reasonable general
    safety net for tilted photos, even though it won't fix every
    difficult case (e.g. text physically overlapped by a graphic
    design element, which no amount of rotation-correction can recover).
    """
    gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY) if len(color_image.shape) == 3 else color_image
    angle = detect_skew_angle(gray)

    (h, w) = color_image.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    rotated = cv2.warpAffine(
        color_image, rotation_matrix, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )
    return rotated


def deskew(gray_image: np.ndarray) -> np.ndarray:
    """
    Rotate an image to correct detected text tilt.

    Parameters
    ----------
    gray_image : np.ndarray
        Grayscale image (before binarization for OCR).

    Returns
    -------
    np.ndarray
        Rotated grayscale image with text approximately horizontal.
    """
    angle = detect_skew_angle(gray_image)

    (h, w) = gray_image.shape[:2]
    center = (w // 2, h // 2)

    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    rotated = cv2.warpAffine(
        gray_image, rotation_matrix, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE  # avoid harsh black corners after rotation
    )
    return rotated
