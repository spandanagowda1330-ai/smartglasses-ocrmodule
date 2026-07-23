"""
ocr_paddle_multilingual.py
----------------------------
Multilingual extension of ocr_paddle.py -- supports English, Kannada,
Hindi, Telugu, and Tamil by loading a PaddleOCR instance per language
and trying candidates until a confident/script-verified result is found.

Why one instance per language (not one universal multilingual model):
PaddleOCR's recognition models are language-specific -- each is trained
on a fixed script/character set (e.g. the Kannada recognizer only knows
Kannada glyphs). There is no single PaddleOCR model covering all 5 of
our languages at once, so multilingual support means trying the right
per-language model(s), not configuring one model differently.

MEMORY DESIGN (changed after a real crash found through testing):
An earlier version of this file cached ALL loaded language models in
memory simultaneously (so trying all 5 languages meant 5 full
deep-learning models loaded at once). On a memory-constrained machine
(and this WILL be more constrained on the target Raspberry Pi hardware
than on a development laptop), this caused the whole Python process to
be silently killed by the operating system partway through -- no error
message, just the process vanishing, which is exactly what happened
when testing multilingual detection in practice.

Fix: each language's model is now loaded fresh and explicitly released
(freed from memory) immediately after use, so at most ONE language
model is ever in memory at a time. This is slower per-call (models get
reloaded rather than reused across calls), but avoids the crash --
correctness and stability matter more than raw speed here, especially
since this will run on a Raspberry Pi eventually.
"""

import gc
import logging
import numpy as np

from language_utils import LANGUAGE_TO_PADDLE_CODE

logger = logging.getLogger(__name__)

_load_failed = set()


def _load_instance(language_name: str):
    """
    Load a fresh PaddleOCR instance for a given language. Returns None
    if that language failed to load (e.g. no internet to download its
    model on first use) -- callers should skip it, not crash.

    Unlike earlier versions of this function, this does NOT cache the
    instance across calls -- see module docstring for why (memory
    usage on constrained hardware).
    """
    if language_name in _load_failed:
        return None

    try:
        from paddleocr import PaddleOCR

        paddle_lang_code = LANGUAGE_TO_PADDLE_CODE[language_name]
        instance = PaddleOCR(
            lang=paddle_lang_code,
            use_doc_orientation_classify=True,
            use_doc_unwarping=False,
            use_textline_orientation=True,
            enable_mkldnn=False,  # see ocr_paddle.py for why this is needed
        )
        logger.info(f"PaddleOCR ({language_name}) model loaded successfully.")
        return instance
    except Exception as e:
        logger.warning(f"PaddleOCR ({language_name}) unavailable: {e}")
        _load_failed.add(language_name)
        return None


def _run_single_language(image: np.ndarray, language_name: str) -> dict:
    """
    Run OCR using one language's model on an image, then explicitly
    release that model from memory before returning -- see module
    docstring for why (avoiding an out-of-memory crash on constrained
    hardware, found through real testing).

    Returns
    -------
    dict with keys: "text", "confidence", "boxes"
        "boxes" is a list of bounding boxes (each a list of 4 [x,y]
        corner points), one per detected text line, in the same order
        as the text lines would appear if you split "text" by newlines.
    """
    instance = _load_instance(language_name)
    if instance is None:
        return {"text": "", "confidence": 0.0, "boxes": []}

    try:
        results = instance.predict(image)
    except Exception as e:
        logger.error(f"PaddleOCR ({language_name}) inference failed: {e}")
        del instance
        gc.collect()
        return {"text": "", "confidence": 0.0, "boxes": []}

    if not results:
        del instance
        gc.collect()
        return {"text": "", "confidence": 0.0, "boxes": []}

    res = results[0]
    texts = res.get("rec_texts", [])
    scores = res.get("rec_scores", [])
    # PaddleOCR's predict() result includes detected polygon boxes under
    # "rec_polys" (recognition-stage boxes) or "dt_polys" (raw detection
    # boxes) depending on version -- we try both for robustness.
    boxes = res.get("rec_polys", res.get("dt_polys", []))

    # Release the model from memory now that we've extracted everything
    # we need from the results -- this is the key change that prevents
    # multiple large models from being resident in memory at once.
    del instance
    gc.collect()

    if not texts:
        return {"text": "", "confidence": 0.0, "boxes": []}

    # Convert numpy arrays/polygons to plain nested lists so this dict
    # is safely JSON-serializable for the final module interface.
    boxes_as_lists = [
        box.tolist() if hasattr(box, "tolist") else box for box in boxes
    ]

    # Sort detected lines into natural top-to-bottom reading order.
    #
    # DESIGN NOTE (learned through extensive real testing): an earlier
    # version of this function tried to auto-detect whether to sort by
    # X or Y (and even tried using each box's own corner geometry) to
    # handle extreme/artistic rotations (e.g. stylized book cover
    # titles rotated ~90 degrees). That approach proved unreliable --
    # different rotated images needed OPPOSITE sort directions, and a
    # more complex geometric fix broke previously-correct cases instead
    # of fixing new ones. Fully general reading-order reconstruction
    # for arbitrarily-rotated decorative text is a genuinely hard,
    # unsolved problem -- professional OCR products use dedicated
    # ML models trained specifically for this, not simple geometry.
    #
    # Given this project's real target use cases (signs, labels, menus,
    # medicine boxes, notices) are normally-oriented horizontal text,
    # NOT artistic/rotated typography, simple top-to-bottom (Y-axis)
    # sorting is the correct, reliable default -- it's what our own
    # deskew step (deskew_color in ocr_interface.py) is designed to
    # produce a good result for, handling moderate tilts (tested up to
    # ~25 degrees) so that Y-sort works correctly even on photos that
    # aren't perfectly level.
    if boxes_as_lists and len(boxes_as_lists) == len(texts):
        def box_center_y(box):
            ys = [point[1] for point in box]
            return sum(ys) / len(ys)

        combined = list(zip(texts, scores if scores else [0] * len(texts), boxes_as_lists))
        combined.sort(key=lambda item: box_center_y(item[2]))
        texts = [item[0] for item in combined]
        scores = [item[1] for item in combined]
        boxes_as_lists = [item[2] for item in combined]

    avg_confidence = float(sum(scores) / len(scores)) if scores else 0.0
    full_text = "\n".join(texts)

    return {
        "text": full_text,
        "confidence": avg_confidence,
        "boxes": boxes_as_lists,
    }



def extract_multilingual(image: np.ndarray, languages: list = None) -> dict:
    """
    Try OCR with each candidate language's model, keep the
    highest-confidence result.

    Parameters
    ----------
    image : np.ndarray
        Image in OpenCV format (BGR).
    languages : list of str, optional
        Which languages to try, e.g. ["English", "Kannada"]. Defaults to
        just ["English"] for speed -- widen this list (or use
        extract_best_language() below) for full multilingual coverage.

    Returns
    -------
    dict with keys: "text", "confidence", "boxes", "language"
        "language" is whichever candidate produced the winning result.
    """
    if languages is None:
        languages = ["English"]

    best = {"text": "", "confidence": -1.0, "boxes": [], "language": "English"}

    for language_name in languages:
        result = _run_single_language(image, language_name)
        if result["confidence"] > best["confidence"]:
            best = {**result, "language": language_name}

    if best["confidence"] < 0:
        best["confidence"] = 0.0

    return best


def _is_self_consistent(language_name: str, text: str) -> bool:
    """
    Check whether a candidate result's OWN recognized text actually
    looks like the language that was attempted.

    IMPORTANT REFINEMENT (found through real testing): Unicode script
    ranges include DIGITS as well as letters (e.g. Devanagari has its
    own numeral glyphs, U+0966-U+096F). A badly garbled OCR reading can
    accidentally include one or two misrecognized numeral characters
    that technically fall in the right Unicode range, without containing
    any REAL words in that language. A real test case: a garbled Hindi
    reading like "3<devanagari-1><devanagari-0>0" was incorrectly
    treated as "genuinely Hindi" because it contained 2 Devanagari
    digit characters -- not real Hindi text at all.

    Fix: require a minimum number of actual script characters (not just
    "more than zero"), which filters out this kind of accidental
    single/double-character false positive while still correctly
    recognizing genuine short words (most real words are 3+ characters).
    """
    from language_utils import detect_language, identify_script

    MIN_SCRIPT_CHARACTERS = 3

    matching_chars = sum(1 for c in text if identify_script(c) == language_name)

    if language_name == "English":
        return detect_language(text) == "English"

    return matching_chars >= MIN_SCRIPT_CHARACTERS and detect_language(text) == language_name


def extract_best_language(image: np.ndarray, verbose: bool = False) -> dict:
    """
    Selection strategy, refined through real testing against two
    distinct failure modes:

    FAILURE MODE 1 (found first): an English model reading Kannada
    glyphs produced confident-looking garbage ("300C3", 64% confidence).
    Fix: don't trust English's own confidence alone -- always check the
    4 Indic languages too unless English's confidence is very high.

    FAILURE MODE 2 (found next, more subtle): a stylized Kannada word
    confused even the correct Kannada model into producing garbled,
    non-Kannada-looking output, but still reported real confidence in
    it (81%). A naive "prefer self-consistent results" rule I initially
    tried backfired here in a different way: English's OWN "self
    consistency" check is inherently unreliable (garbage Latin text is
    indistinguishable from real English using script alone), so it was
    incorrectly treated as just as trustworthy as a genuine Indic-script
    match, letting a confident-but-wrong English guess beat a
    correct-but-less-confident Kannada guess in testing.

    Current strategy (verified against both failure modes before
    shipping -- see project test notes):
    1. Try all 4 Indic languages (Kannada/Hindi/Telugu/Tamil).
    2. If ANY of them produced text that is genuinely self-consistent
       (i.e. actually contains real characters of that script -- a
       reliable positive signal), pick the highest-confidence one
       AMONG those self-consistent candidates. English is not even
       considered at this stage, regardless of its confidence, because
       a real script match is stronger evidence than an unverifiable
       English confidence number.
    3. Only if NONE of the 4 Indic candidates are self-consistent
       (nothing genuinely readable as an Indic script was found) do we
       fall back to comparing raw confidence across all 5 candidates
       (including English) -- at this point we have no positive
       evidence for any specific Indic language, so confidence-based
       fallback (which naturally tends to default to English/Latin-like
       output) is the reasonable last resort.

    For speed, English is still tried FIRST and used as an immediate
    shortcut if its confidence is very high -- this keeps the common
    case (English signs/labels, which don't need the Indic check at
    all) fast.
    """
    ENGLISH_CONFIDENCE_THRESHOLD = 0.90

    english_result = _run_single_language(image, "English")

    if english_result["confidence"] >= ENGLISH_CONFIDENCE_THRESHOLD:
        if verbose:
            logger.info(
                f"English confidence very high "
                f"({english_result['confidence']:.2f}) -- skipping other languages."
            )
        return {**english_result, "language": "English", "script_verified": True}

    if verbose:
        logger.info(
            f"English confidence not high enough to trust alone "
            f"({english_result['confidence']:.2f}) "
            f"-- trying Kannada, Hindi, Telugu, Tamil."
        )

    indic_results = {}
    for language_name in ("Kannada", "Hindi", "Telugu", "Tamil"):
        result = _run_single_language(image, language_name)
        consistent = _is_self_consistent(language_name, result["text"])
        if verbose:
            logger.info(
                f"[{language_name}] confidence={result['confidence']:.2f}, "
                f"self_consistent={consistent}"
            )
        indic_results[language_name] = (result, consistent)

    self_consistent_candidates = {
        lang: res for lang, (res, consistent) in indic_results.items() if consistent
    }

    if self_consistent_candidates:
        best_language = max(
            self_consistent_candidates,
            key=lambda lang: self_consistent_candidates[lang]["confidence"],
        )
        best_result = self_consistent_candidates[best_language]
        if verbose:
            logger.info(
                f"Final choice: {best_language} (genuinely script-matched, "
                f"confidence={best_result['confidence']:.2f})"
            )
        return {**best_result, "language": best_language, "script_verified": True}

    # Nothing was genuinely self-consistent -- fall back to comparing
    # raw confidence across everything, including English.
    all_candidates = {"English": english_result}
    all_candidates.update({lang: res for lang, (res, _) in indic_results.items()})
    best_language = max(all_candidates, key=lambda lang: all_candidates[lang]["confidence"])
    best_result = all_candidates[best_language]

    if verbose:
        logger.info(
            f"No candidate was genuinely script-consistent -- falling back to "
            f"highest raw confidence: {best_language} "
            f"(confidence={best_result['confidence']:.2f})"
        )

    return {**best_result, "language": best_language, "script_verified": False}
