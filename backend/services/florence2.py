"""
Florence-2 service for SeenSense-v3.

Provides:
  - OD-only object detection (CAPTION_TO_PHRASE_GROUNDING removed — see analysis)
  - Dense region captions on full frame for spatial descriptions
  - Per-crop detailed caption for generic labels (box / bag / bottle etc.)
  - Per-crop EasyOCR to capture brand/product text
  - Full-frame OCR

Architecture notes:
  - Model loads once at startup and stays on MPS (M4 Max) or CPU
  - All inference runs synchronously; callers use asyncio.to_thread
  - YOLO remains the fallback detector — Florence does not gate the pipeline alone
  - Vocab/CAPTION_TO_PHRASE_GROUNDING removed: static vocab failed to bridge
    user queries to generic labels (e.g. "BaByliss trimmer" → "box"). Per-crop
    OCR + detailed captions solve this more reliably without vocabulary guessing.
"""
import logging
import os
import time
import traceback

import torch
from PIL import Image

logger = logging.getLogger(__name__)

FLORENCE_MODEL_ID = os.getenv("FLORENCE2_MODEL", "microsoft/Florence-2-large")
FLORENCE_CONF_THRESHOLD = float(os.getenv("FLORENCE2_CONF_THRESHOLD", "0.35"))
FLORENCE_MAX_NEW_TOKENS = int(os.getenv("FLORENCE2_MAX_TOKENS", "256"))
# num_beams=1 (greedy) — transformers ≥4.44 DynamicCache is incompatible with
# Florence-2's custom BART decoder when num_beams > 1. Greedy is also faster.
FLORENCE_NUM_BEAMS = int(os.getenv("FLORENCE2_NUM_BEAMS", "1"))


# Canonical label normalisation map — maps Florence raw outputs to consistent names
_CANONICAL_MAP: dict[str, str] = {
    "key": "keys", "house key": "keys", "car key": "keys",
    "key ring": "keys", "keychain": "keys", "key fob": "keys",
    "spectacles": "glasses", "eyeglasses": "glasses",
    "reading glasses": "glasses", "sunglasses": "glasses", "eyewear": "glasses",
    "smartphone": "phone", "mobile phone": "phone", "iphone": "phone",
    "mobile": "phone", "cell phone": "phone", "cellphone": "phone",
    "pill": "pill bottle", "medication": "pill bottle",
    "medicine": "pill bottle", "prescription": "pill bottle",
    "medicine strip": "pill bottle", "tablets": "pill bottle",
    "billfold": "wallet", "card holder": "wallet",
    "macbook": "laptop", "notebook computer": "laptop",
    "tv remote": "remote control", "television remote": "remote control",
    "remote": "remote control",
    "passport": "document", "id card": "document",
    "handbag": "bag", "backpack": "bag", "tote bag": "bag",
    "shoulder bag": "bag", "suitcase": "bag",
    "earphones": "headphones", "earbuds": "headphones", "airpods": "headphones",
    "cable": "charger", "charging cable": "charger",
    "stuffed animal": "doll", "plush toy": "doll", "plush": "doll",
    "teddy bear": "doll", "action figure": "doll", "figurine": "doll",
}

# ── Runtime state ─────────────────────────────────────────────────────────────
_model = None
_processor = None
_device: str = "cpu"


# ── Model loading ─────────────────────────────────────────────────────────────

def _get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model():
    """
    Load Florence-2 at startup. Called once from lifespan.
    Gracefully falls back to YOLO-only mode if loading fails.
    """
    global _model, _processor, _device
    if _model is not None:
        return

    try:
        from transformers import AutoModelForCausalLM, AutoProcessor  # noqa: PLC0415

        _device = _get_device()
        # float32 for MPS stability; float16 triggers _supports_sdpa compat issues
        dtype = torch.float32

        logger.info("Loading Florence-2 (%s) on %s ...", FLORENCE_MODEL_ID, _device)
        t0 = time.monotonic()

        _processor = AutoProcessor.from_pretrained(
            FLORENCE_MODEL_ID, trust_remote_code=True
        )
        _model = AutoModelForCausalLM.from_pretrained(
            FLORENCE_MODEL_ID,
            dtype=dtype,
            trust_remote_code=True,
            attn_implementation="eager",  # disables SDPA — avoids _supports_sdpa compat issue
        ).to(_device)
        _model.eval()

        elapsed = time.monotonic() - t0
        logger.info("Florence-2 loaded in %.1fs on %s", elapsed, _device)

    except Exception as exc:
        logger.error(
            "Florence-2 failed to load: %s — pipeline will use YOLO-only mode", exc
        )
        _model = None
        _processor = None


def is_loaded() -> bool:
    return _model is not None and _processor is not None


# ── Core task runner ──────────────────────────────────────────────────────────

def _run_task(task_prompt: str, image: Image.Image, text_input: str = "") -> dict:
    """Run a single Florence-2 task and return post-processed output dict."""
    if not is_loaded():
        raise RuntimeError("Florence-2 model not loaded")

    full_prompt = task_prompt + text_input
    inputs = _processor(text=full_prompt, images=image, return_tensors="pt")
    inputs = {k: v.to(_device) for k, v in inputs.items()}

    pixel_values = inputs.get("pixel_values")
    if pixel_values is None:
        raise ValueError("Processor returned None pixel_values — image may be invalid")

    with torch.inference_mode():
        generated_ids = _model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=pixel_values,
            max_new_tokens=FLORENCE_MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=FLORENCE_NUM_BEAMS,
            # use_cache=False: Florence-2's custom BART decoder uses the old
            # tuple-of-tuples past_key_values format which is incompatible with
            # transformers ≥4.44's DynamicCache. Disabling KV-cache avoids the
            # mismatch. Inference is still fast at max_new_tokens=256 on MPS.
            use_cache=False,
        )

    generated_text = _processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    return _processor.post_process_generation(
        generated_text,
        task=task_prompt,
        image_size=(image.width, image.height),
    )


# ── Detection tasks ───────────────────────────────────────────────────────────

def detect_od(image: Image.Image) -> list[dict]:
    """
    Run Florence-2 OD for canonical labels — catches objects not in the custom vocab.
    Returns [{label, raw_label, confidence, bbox, source}]
    """
    result = _run_task("<OD>", image)
    data = result.get("<OD>", {})
    return _parse_detection_output(data, source="florence_od", default_conf=0.70)


def _parse_detection_output(
    data: dict, source: str, default_conf: float
) -> list[dict]:
    detections = []
    bboxes = data.get("bboxes", [])
    labels = data.get("labels", [])
    for bbox, label in zip(bboxes, labels):
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = bbox
        if (x2 - x1) < 10 or (y2 - y1) < 10:
            continue  # degenerate box
        detections.append({
            "label": normalize_label(label),
            "raw_label": label,
            "confidence": default_conf,
            "bbox": {
                "x1": round(float(x1), 2),
                "y1": round(float(y1), 2),
                "x2": round(float(x2), 2),
                "y2": round(float(y2), 2),
            },
            "source": source,
        })
    return detections


# ── Caption and OCR tasks ─────────────────────────────────────────────────────

def dense_region_caption(image: Image.Image) -> list[dict]:
    """
    Generate natural language descriptions for every detected region.
    Returns [{bbox, caption}]
    """
    result = _run_task("<DENSE_REGION_CAPTION>", image)
    data = result.get("<DENSE_REGION_CAPTION>", {})
    regions = []
    for bbox, caption in zip(data.get("bboxes", []), data.get("labels", [])):
        if len(bbox) != 4 or not caption:
            continue
        x1, y1, x2, y2 = bbox
        regions.append({
            "bbox": {"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)},
            "caption": str(caption).strip(),
        })
    return regions


def ocr_frame(image: Image.Image) -> str:
    """Extract all visible text from the full frame in one pass."""
    result = _run_task("<OCR>", image)
    return (result.get("<OCR>") or "").strip()


def find_caption_for_box(bbox: dict, regions: list[dict]) -> str:
    """
    Find the Florence-2 dense caption best matching a detection bounding box.
    Uses IoU matching; returns empty string if no region has IoU > 0.3.
    """
    best_iou, best_caption = 0.0, ""
    for region in regions:
        iou = _bbox_iou(bbox, region["bbox"])
        if iou > best_iou:
            best_iou, best_caption = iou, region["caption"]
    return best_caption if best_iou > 0.3 else ""


# ── Label normalisation ───────────────────────────────────────────────────────

def normalize_label(raw: str) -> str:
    """Map a raw Florence-2 output label to a canonical object name."""
    cleaned = raw.lower().strip().rstrip(".")
    return _CANONICAL_MAP.get(cleaned, cleaned)


# ── Geometry helpers ──────────────────────────────────────────────────────────

def _bbox_iou(a: dict, b: dict) -> float:
    ax1, ay1, ax2, ay2 = a["x1"], a["y1"], a["x2"], a["y2"]
    bx1, by1, bx2, by2 = b["x1"], b["y1"], b["x2"], b["y2"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def get_position_label(bbox: dict, image_size: tuple[int, int]) -> str:
    """
    Return a coarse spatial label ('left', 'right', 'top', 'bottom', 'centre')
    based on where the object's centre falls in the frame.
    Preserves spatial reasoning that was implicit in v2's context_labels.
    """
    img_w, img_h = image_size
    cx = (bbox["x1"] + bbox["x2"]) / 2
    cy = (bbox["y1"] + bbox["y2"]) / 2
    h_zone = "left" if cx < img_w / 3 else ("right" if cx > 2 * img_w / 3 else "centre")
    v_zone = "top" if cy < img_h / 3 else ("bottom" if cy > 2 * img_h / 3 else "mid")
    if h_zone == "centre" and v_zone == "mid":
        return "centre"
    if v_zone == "mid":
        return h_zone
    return f"{v_zone}-{h_zone}"
