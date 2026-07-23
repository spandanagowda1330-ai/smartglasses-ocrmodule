"""
preprocess.py
--------------
Cleans a raw camera image so Tesseract can read text from it more accurately.

Why this file exists:
Tesseract (the OCR engine) is a pattern-matcher trained mostly on clean,
high-contrast, black-text-on-white-background scans. Real camera input from
Smart Glasses is messy: uneven lighting, blur, tilt, noise. If we feed raw
frames straight into Tesseract, accuracy drops sharply. This module fixes
the image BEFORE OCR ever sees it.
"""

import cv2
import numpy as np

from deskew import deskew
from page_crop import crop_to_page


def load_image(image_path: str) -> np.ndarray:
    """
    Load an image from disk into memory as a NumPy array (OpenCV's native format).

    Parameters
    ----------
    image_path : str
        Path to the image file (.jpg, .png, etc.)

    Returns
    -------
    np.ndarray
        Image in BGR color format (OpenCV's default channel order).

    Raises
    ------
    FileNotFoundError
        If the image cannot be read (bad path or corrupted file).
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image at path: {image_path}")
    return image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Convert a BGR color image to a single-channel grayscale image.

    Why: OCR does not need color information — it only cares about shapes
    (edges of letters). Working in grayscale is faster and removes color
    noise that has no bearing on character shape.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def denoise(gray_image: np.ndarray) -> np.ndarray:
    """
    Remove sensor noise using a Gaussian blur before thresholding.

    Why Gaussian instead of a light median here: our earlier attempt used
    median blur with a small kernel (3x3), which was not strong enough to
    smooth out camera sensor grain. When that grainy image went into
    adaptive thresholding, tiny brightness fluctuations in the "flat"
    background were repeatedly flipped black/white, producing speckle
    noise instead of a clean background. A slightly stronger Gaussian blur
    smooths those fluctuations out while still preserving text edges,
    because text strokes are much larger than the noise grain.
    """
    return cv2.GaussianBlur(gray_image, (5, 5), 0)


def adaptive_threshold(gray_image: np.ndarray) -> np.ndarray:
    """
    Convert grayscale image into a clean black-and-white (binary) image,
    using a threshold that adapts to local lighting conditions.

    Why adaptive (not a single global threshold): a Smart Glasses user will
    photograph text under all kinds of lighting — a sunlit signboard, a dim
    restaurant menu, a shadowed page. A single global brightness cutoff would
    fail on half of these. Adaptive thresholding calculates the cutoff
    separately for small regions of the image, so it stays robust across
    uneven lighting.

    Parameter tuning notes (learned from debugging):
    - blockSize increased from 31 -> 41: a larger neighborhood means the
      local "average brightness" is computed over a wider area, making it
      less sensitive to small per-pixel noise fluctuations.
    - C increased from 2 -> 15: C is subtracted from the local mean before
      comparing. A low C made borderline background pixels flip to black
      randomly (speckle). A higher C pushes the cutoff down, so only
      genuinely darker pixels (actual text strokes) turn black.
    """
    return cv2.adaptiveThreshold(
        gray_image,
        255,                              # value assigned to pixels above threshold
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,    # weighted Gaussian neighborhood
        cv2.THRESH_BINARY,
        41,                                # neighborhood block size (must be odd)
        15                                 # constant subtracted from the mean
    )


def measure_blur(gray_image: np.ndarray) -> float:
    """
    Estimate how blurry an image is using the variance of its Laplacian.

    Why this works: the Laplacian operator highlights edges (rapid
    brightness changes). A sharp image has many strong, well-defined
    edges -> high variance in the Laplacian response. A blurry image has
    edges smeared out -> low variance. This is a widely used, simple blur
    metric (no deep learning needed).

    Returns
    -------
    float
        Higher = sharper. Lower = blurrier. There's no universal
        "blurry" cutoff -- it depends on image resolution and content,
        so we calibrate a threshold empirically (see BLUR_THRESHOLD).
    """
    return cv2.Laplacian(gray_image, cv2.CV_64F).var()


# Calibrated empirically: sharp test images scored 1600-3300,
# a genuinely blurry photo scored ~67. 300 sits safely between them.
BLUR_THRESHOLD = 300


def enhance_contrast(gray_image: np.ndarray) -> np.ndarray:
    """
    Boost local contrast using CLAHE (Contrast Limited Adaptive
    Histogram Equalization).

    Why this helps blurry images specifically: blur softens the
    brightness difference between text and background. CLAHE stretches
    contrast within small local regions (not the whole image at once,
    which avoids over-brightening already-bright areas), making the
    remaining text-vs-background difference easier for Tesseract to
    pick up on. Tested experimentally: this fixed a real misread
    ("Kobotics" -> correctly "Robotics") on a genuinely blurry photo.
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray_image)


def sharpen(gray_image: np.ndarray) -> np.ndarray:
    """
    Apply an unsharp mask to boost edge contrast on soft/blurry images.

    Why NOT also apply adaptive_threshold on blurry images: binarization
    forces every pixel to pure black or white. On a sharp, high-contrast
    image that's fine -- but on a blurry image, the soft gradient between
    text and background still carries usable shape information for
    Tesseract's neural engine. Forcing a hard black/white cutoff throws
    that information away and *reduces* accuracy (verified experimentally
    on a real blurry test photo -- see project notes).
    """
    gaussian = cv2.GaussianBlur(gray_image, (0, 0), sigmaX=3)
    return cv2.addWeighted(gray_image, 1.5, gaussian, -0.5, 0)


def resize_for_ocr(image: np.ndarray, target_width: int = 1024) -> np.ndarray:
    """
    Resize an image to a consistent target width before OCR, preserving
    aspect ratio.

    Why this matters:
    - Very SMALL images (e.g. a low-res webcam frame, or small text far
      from the camera) don't give either OCR engine enough pixel detail
      per character -- upscaling first (using high-quality cubic
      interpolation) gives the recognizer more pixels to work with,
      often improving accuracy on small text.
    - Very LARGE images (e.g. a high-res phone photo) cost extra
      processing time for no accuracy benefit beyond a certain point,
      and can slow down real-time webcam use unnecessarily.

    Parameters
    ----------
    image : np.ndarray
        Color or grayscale image, any size.
    target_width : int
        Desired width in pixels. Height is scaled proportionally to
        preserve the original aspect ratio (distorting aspect ratio
        would distort character shapes and hurt accuracy).

    Returns
    -------
    np.ndarray
        Resized image. If the image is already very close to the target
        width, it's returned unchanged (avoids pointless recomputation).
    """
    height, width = image.shape[:2]

    if abs(width - target_width) < 20:  # already close enough
        return image

    scale = target_width / width
    new_height = int(height * scale)

    interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(image, (target_width, new_height), interpolation=interpolation)


def preprocess_for_ocr(image_path: str) -> np.ndarray:
    """
    Full preprocessing pipeline:
    load -> grayscale -> crop to page (if detected) -> deskew ->
    (adaptive choice based on blur) -> clean image ready for OCR.

    This is the single function the OCR module will call. Internally it
    chains the smaller functions above, each of which you can test and
    tune independently.

    Step order matters:
    1. Page cropping runs FIRST, before deskew -- removing background
       clutter (e.g. a wooden table) also makes the deskew angle
       detection more reliable, since it won't be confused by background
       edges that aren't part of the actual text.
    2. Deskew runs on the (possibly cropped) image to straighten tilted
       text.
    3. Blur is measured, and a lighter (contrast+sharpen) or more
       aggressive (denoise+binarize) path is chosen. This matters
       because a single fixed pipeline that works well on sharp/noisy
       images can actively hurt accuracy on blurry ones -- verified by
       direct experiment, not just theory.
    """
    image = load_image(image_path)
    gray = to_grayscale(image)
    cropped = crop_to_page(gray)
    straightened = deskew(cropped)

    blur_score = measure_blur(straightened)

    if blur_score < BLUR_THRESHOLD:
        enhanced = enhance_contrast(straightened)
        return sharpen(enhanced)
    else:
        denoised = denoise(straightened)
        binary = adaptive_threshold(denoised)
        return binary
