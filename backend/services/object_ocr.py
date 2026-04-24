"""
OCR service for extracting visible text from object crops.
Enables product-identity resolution (e.g. reading "Coke Zero" from a can,
"Omega-3" from a supplement bottle, or "Samsung" from a box).

Uses EasyOCR with a graceful fallback if the library is not installed.
"""
import logging
import os
import re
from PIL import Image

logger = logging.getLogger(__name__)

OCR_ENABLED = os.getenv("OBJECT_OCR_ENABLED", "true").lower() == "true"
# Increased from 48 to 80px — tiny crops produce single-letter noise ("C", "E", "1")
OCR_MIN_CROP_PX = int(os.getenv("OBJECT_OCR_MIN_CROP_PX", "80"))
OCR_MIN_CONFIDENCE = float(os.getenv("OBJECT_OCR_MIN_CONFIDENCE", "0.50"))
OCR_MAX_CHARS = int(os.getenv("OBJECT_OCR_MAX_CHARS", "120"))
# Minimum number of meaningful word characters for OCR result to be accepted
OCR_MIN_WORD_CHARS = int(os.getenv("OBJECT_OCR_MIN_WORD_CHARS", "4"))

_reader = None
_reader_available: bool | None = None  # None = untested, True = ok, False = unavailable


def _get_reader():
    global _reader, _reader_available
    if _reader_available is False:
        return None
    if _reader is not None:
        return _reader

    try:
        import easyocr  # noqa: PLC0415
        _reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        _reader_available = True
        logger.info("EasyOCR reader loaded (CPU mode)")
        return _reader
    except ImportError:
        logger.warning(
            "easyocr not installed — OCR disabled. "
            "Install with: pip install easyocr"
        )
        _reader_available = False
        return None
    except Exception as exc:
        logger.warning("EasyOCR reader load failed: %s — OCR disabled", exc)
        _reader_available = False
        return None


def extract_ocr_text(crop: Image.Image) -> str:
    """
    Extract visible text from an object crop using EasyOCR.
    Returns empty string if OCR is disabled, unavailable, or the crop is too small.
    """
    if not OCR_ENABLED:
        return ""

    w, h = crop.size
    if w < OCR_MIN_CROP_PX or h < OCR_MIN_CROP_PX:
        return ""

    reader = _get_reader()
    if reader is None:
        return ""

    try:
        import numpy as np  # noqa: PLC0415
        arr = np.array(crop.convert("RGB"))
        results = reader.readtext(arr, detail=1)
        texts: list[str] = []
        for (_bbox, text, confidence) in results:
            text = text.strip()
            if not text or confidence < OCR_MIN_CONFIDENCE:
                continue
            # Reject noise: must have at least OCR_MIN_WORD_CHARS consecutive
            # word characters (letters/digits). Filters out ".", "-", "C", "1" etc.
            if not re.search(r'[A-Za-z0-9]{%d,}' % OCR_MIN_WORD_CHARS, text):
                continue
            texts.append(text)
        combined = " ".join(texts)[:OCR_MAX_CHARS]
        return combined.strip()
    except Exception as exc:
        logger.debug("OCR extraction failed: %s", exc)
        return ""


def is_ocr_available() -> bool:
    """Return True if EasyOCR is installed and loaded successfully."""
    return _get_reader() is not None
