"""
page_crop.py
-------------
Detects a page/document boundary within a photo (e.g. a sheet of paper
lying on a cluttered table) and crops + flattens it to a clean top-down
view, removing background clutter before OCR ever runs.

Why this matters for Smart Glasses:
A user photographing a menu, label, or page will often capture background
clutter around it (a table, a hand, a wall). That clutter can fool our
thresholding step into treating background texture as "text", adding
noise to the OCR output. This module isolates just the actual
document/label region first.

Safety design: this only activates when a clearly separate rectangular
region is detected. If the photographed subject already fills the frame
(e.g. a signboard photographed close-up, with no separate background),
this step safely does nothing and the original image passes through
unchanged.
"""

import cv2
import numpy as np


def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Sort 4 arbitrary corner points into a consistent order:
    top-left, top-right, bottom-right, bottom-left.

    Why this is necessary: approxPolyDP returns corners in an arbitrary
    order depending on where it started tracing the contour. A
    perspective transform needs to know exactly which input corner maps
    to which output corner, or the image comes out flipped/skewed.
    """
    rect = np.zeros((4, 2), dtype="float32")

    # Top-left has the smallest (x+y); bottom-right has the largest.
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    # Top-right has the smallest (y-x) difference; bottom-left the largest.
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


def find_page_contour(gray_image: np.ndarray):
    """
    Attempt to find a distinct page/document boundary in the image.

    Returns
    -------
    np.ndarray or None
        4 corner points of the detected page, or None if no reliable
        separate page region was found (e.g. subject already fills frame).
    """
    blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    image_area = gray_image.shape[0] * gray_image.shape[1]
    area_ratio = cv2.contourArea(largest) / image_area

    # Only treat this as a genuine "separate page" if it's a meaningful
    # chunk of the frame, but NOT almost the entire frame (which means
    # there's no real separate background to crop out).
    if area_ratio < 0.15 or area_ratio > 0.95:
        return None

    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.02 * peri, True)

    # A page/document should approximate to a 4-sided shape.
    if len(approx) != 4:
        return None

    return approx.reshape(4, 2).astype("float32")


def crop_to_page(gray_image: np.ndarray) -> np.ndarray:
    """
    If a distinct page boundary is found, crop and flatten it to a clean
    top-down rectangle. Otherwise, return the image unchanged.
    """
    corners = find_page_contour(gray_image)
    if corners is None:
        return gray_image  # nothing distinct to crop -- pass through safely

    rect = order_points(corners)
    (tl, tr, br, bl) = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = int(max(width_a, width_b))

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = int(max(height_a, height_b))

    # Guard against degenerate detections producing a near-zero-size crop
    if max_width < 50 or max_height < 50:
        return gray_image

    dst = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1]
    ], dtype="float32")

    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(gray_image, matrix, (max_width, max_height))

    # Trim a small margin to remove leftover border-edge artifacts
    # (the page's physical edge line can otherwise get misread as "|").
    margin = 0.03
    h, w = warped.shape
    my, mx = int(h * margin), int(w * margin)
    trimmed = warped[my:h - my, mx:w - mx]

    return trimmed
