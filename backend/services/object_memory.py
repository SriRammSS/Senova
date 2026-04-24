"""
Object indexing pipeline for SeenSense-v3.

Detection gating
────────────────
Florence-2 path  (novel frames OR query-active window):
  1. CAPTION_TO_PHRASE_GROUNDING → custom-vocab detections
  2. OD sweep → canonical labels; merged with vocab detections (IoU dedup)
  3. DENSE_REGION_CAPTION → rich per-region description
  4. OCR → full-frame text (single pass, replaces per-crop EasyOCR)
  Confidence-based YOLO fallback: if Florence returns 0 boxes or
  avg_confidence < FLORENCE_CONF_THRESHOLD → silently run YOLO.

YOLO path  (heartbeat frames in static scenes, Florence not active):
  YOLO detect → existing colour/shape/OCR attribute pipeline (unchanged).

Attribute representation (v3)
──────────────────────────────
  attribute_text — deterministic, structured  (used for CLIP retrieval scoring)
                   "{colour} {shape} {size} {canonical_label} {ocr} {position}"
  description    — Florence-2 dense caption   (stored separately; sent to Claude)

Track association, blending, lifecycle, and storage are identical to v2.
"""

import io
import logging
import os
import time
import traceback
from datetime import datetime, timezone

from PIL import Image

import services.metrics as metrics
from services.clip import cosine_similarity, embed_pil_image
from services.object_attributes import extract_attributes
from services.object_detector import detect_objects
from services.object_ocr import extract_ocr_text
from services.open_vocab import generate_open_vocab_labels
from services.text_embeddings import embed_text_semantic
from services.storage import (
    create_object_track,
    get_recent_object_tracks,
    patch_object_track,
    store_object_observation,
    update_object_track,
)

logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────
TRACK_LOOKBACK_HOURS = int(os.getenv("OBJECT_TRACK_LOOKBACK_HOURS", "24"))
TRACK_ASSOC_THRESHOLD = float(os.getenv("OBJECT_TRACK_ASSOC_THRESHOLD", "0.68"))
EMBEDDING_WEIGHT = float(os.getenv("OBJECT_TRACK_EMBEDDING_WEIGHT", "0.65"))
IOU_WEIGHT = float(os.getenv("OBJECT_TRACK_IOU_WEIGHT", "0.25"))
RECENCY_WEIGHT = float(os.getenv("OBJECT_TRACK_RECENCY_WEIGHT", "0.10"))
STALE_TRACK_HOURS = float(os.getenv("OBJECT_TRACK_STALE_HOURS", "24"))
MERGE_TRACK_HOURS = float(os.getenv("OBJECT_TRACK_MERGE_HOURS", "72"))
FLORENCE_CONF_THRESHOLD = float(os.getenv("FLORENCE2_CONF_THRESHOLD", "0.35"))
QUERY_ACTIVE_WINDOW_S = float(os.getenv("FLORENCE_QUERY_ACTIVE_SECONDS", "30.0"))

_last_query_time: float = 0.0


def mark_query_active():
    """Called when a user query arrives. Boosts Florence usage for 30 s."""
    global _last_query_time
    _last_query_time = time.monotonic()


def _is_query_active() -> bool:
    return (time.monotonic() - _last_query_time) < QUERY_ACTIVE_WINDOW_S


def _should_use_florence(dedup_reason: str) -> bool:
    """
    Gate Florence-2 based on frame novelty and query activity.
    - Novel frames: always use Florence (new scene content)
    - Heartbeat in query-active window: use Florence (user is interacting)
    - Heartbeat in idle static scene: YOLO only (cheaper, sufficient)
    """
    try:
        from services.florence2 import is_loaded  # noqa: PLC0415
        if not is_loaded():
            return False
    except ImportError:
        return False

    if dedup_reason == "novel":
        return True
    if _is_query_active():
        return True
    return False


# ── Image quality checks + preprocessing ─────────────────────────────────────

# Minimum mean luminance (0-255) for a frame to be considered worth processing.
# Frames below this threshold are in complete darkness — detection would return
# nothing meaningful and all downstream compute is wasted.
_MIN_FRAME_LUMINANCE = float(os.getenv("MIN_FRAME_LUMINANCE", "12.0"))


def _mean_luminance(image: Image.Image) -> float:
    """Compute mean Rec.709 luminance of the image (0–255)."""
    try:
        small = image.resize((64, 64)).convert("RGB")
        total = 0.0
        for r, g, b in small.getdata():
            total += 0.2126 * r + 0.7152 * g + 0.0722 * b
        return total / (64 * 64)
    except Exception:
        return 128.0  # assume OK on error


def _ocr_enhanced_image(image: Image.Image) -> Image.Image:
    """
    Return a contrast-enhanced + sharpened copy of the image for OCR.
    Applied only before EasyOCR — detection (Florence/YOLO) uses the original.

    Why:
    - EasyOCR benefits greatly from higher contrast between text and background.
    - Unsharp masking makes letter edges crisper → fewer misread characters.
    - We do NOT apply this before Florence/YOLO: those models were trained on
      natural images and sharpening artifacts can inflate false detections.
    """
    from PIL import ImageEnhance, ImageFilter  # noqa: PLC0415

    mean_lum = _mean_luminance(image)

    enhanced = image
    # Boost brightness only for dark frames (mean lum < 80)
    if mean_lum < 80:
        factor = min(2.5, 100.0 / max(mean_lum, 5.0))
        enhanced = ImageEnhance.Brightness(enhanced).enhance(factor)

    # Always apply moderate contrast enhancement and gentle sharpening
    enhanced = ImageEnhance.Contrast(enhanced).enhance(1.4)
    enhanced = enhanced.filter(ImageFilter.UnsharpMask(radius=1.5, percent=120, threshold=3))

    return enhanced


# ── Florence-2 detection path ─────────────────────────────────────────────────

def _detect_with_florence(image: Image.Image, image_size: tuple[int, int]) -> list[dict]:
    """
    Run the Florence-2 detection pipeline (OD-only, no vocab grounding).

    Pipeline:
      1. <OD>  — canonical object detection
      2. <DENSE_REGION_CAPTION> — spatial descriptions per region
      3. <OCR> — full-frame text extraction
      4. Enrich each detection with caption, position, OCR text

    Returns [] on any failure — caller falls back to YOLO.
    """
    from services.florence2 import (  # noqa: PLC0415
        dense_region_caption,
        detect_od,
        find_caption_for_box,
        get_position_label,
        ocr_frame,
    )

    t0 = time.monotonic()
    metrics.increment("florence_calls")

    try:
        # Step 1: OD detection only (vocab grounding removed — see analysis)
        all_dets = detect_od(image)

        # Confidence-based fallback: 0 boxes → YOLO
        if not all_dets:
            logger.debug("Florence OD returned 0 detections — triggering YOLO fallback")
            metrics.increment("yolo_fallback_triggered")
            return []

        avg_conf = sum(d["confidence"] for d in all_dets) / len(all_dets)
        if avg_conf < FLORENCE_CONF_THRESHOLD:
            logger.debug(
                "Florence avg confidence %.2f < %.2f — triggering YOLO fallback",
                avg_conf, FLORENCE_CONF_THRESHOLD,
            )
            metrics.increment("yolo_fallback_triggered")
            return []

        # Step 2: Dense region captions for spatial descriptions
        regions = dense_region_caption(image)

        # Step 3: Full-frame OCR on contrast-enhanced image (better text reading)
        frame_ocr = ocr_frame(_ocr_enhanced_image(image))

        # Step 4: Enrich each detection
        enriched = []
        for det in all_dets:
            caption = find_caption_for_box(det["bbox"], regions)
            position = get_position_label(det["bbox"], image_size)
            enriched.append({
                **det,
                "description": caption,
                "ocr_text": frame_ocr,
                "position": position,
            })

        elapsed_ms = (time.monotonic() - t0) * 1000
        metrics.record_latency(elapsed_ms)
        metrics.increment("florence_success")
        logger.debug("Florence pipeline: %d detections in %.0fms", len(enriched), elapsed_ms)
        return enriched

    except Exception as exc:
        logger.error(
            "Florence-2 pipeline failed: %s — falling back to YOLO\n%s",
            exc,
            traceback.format_exc(),
        )
        metrics.increment("yolo_fallback_triggered")
        return []


# ── Attribute extraction ──────────────────────────────────────────────────────

def _extract_crop_attributes_florence(
    crop: Image.Image,
    detection: dict,
    all_detections: list[dict],
    image_size: tuple[int, int],
) -> dict:
    """
    v3 attribute extraction for Florence-detected objects.

    attribute_text  → structured string (colour + shape + label + OCR + position)
    description     → dense caption + per-crop detailed caption for generic labels
    open_vocab_labels → empty

    Fix 3: Per-crop EasyOCR — reads brand text (e.g. 'BaByliss FX Pro') from object surface.
    Fix 4: Per-crop detailed caption for generic labels (box/bag/bottle) — richer than OD label alone.
    """
    label = detection.get("label", "")
    position = detection.get("position", "")

    # Per-crop EasyOCR on a contrast-enhanced version of the crop.
    # Enhancement runs here (not on full image) so detection colours remain accurate.
    enhanced_crop = _ocr_enhanced_image(crop)
    crop_ocr = extract_ocr_text(enhanced_crop).strip()
    # Also keep full-frame OCR as fallback if crop OCR is empty
    frame_ocr = (detection.get("ocr_text") or "").strip()
    ocr_text = crop_ocr or frame_ocr

    # Colour/shape/context (fast, deterministic)
    attrs = extract_attributes(crop, detection, all_detections, image_size, ocr_text)

    # Append spatial position to attribute_text
    if position and position not in attrs.get("attribute_text", ""):
        attrs["attribute_text"] = (attrs.get("attribute_text", "") + " " + position).strip()

    # Description: dense region caption from the full frame.
    # Per-crop DETAILED_CAPTION was tried and removed — Florence-2 halluccinates
    # on small crops (e.g. returned "man with gun" for a plain bag).
    dense_caption = (detection.get("description") or "").strip()

    # Append OCR text to description so it's visible to Claude during retrieval
    if ocr_text and ocr_text not in dense_caption:
        description = (dense_caption + " " + ocr_text).strip() if dense_caption else ocr_text
    else:
        description = dense_caption

    attrs["description"] = description
    attrs["open_vocab_labels"] = []
    return attrs


def _extract_crop_attributes_yolo(
    crop: Image.Image,
    detection: dict,
    all_detections: list[dict],
    image_size: tuple[int, int],
) -> dict:
    """
    v2-identical attribute extraction for YOLO-detected objects.
    Used on YOLO path and as fallback.
    """
    ocr_text = extract_ocr_text(crop)
    attrs = extract_attributes(crop, detection, all_detections, image_size, ocr_text)
    open_vocab = generate_open_vocab_labels(crop, detection["label"])
    attrs["open_vocab_labels"] = open_vocab
    attrs["description"] = ""
    return attrs


# ── Track lifecycle (unchanged from v2) ──────────────────────────────────────

def _bbox_iou(a: dict, b: dict) -> float:
    required = {"x1", "y1", "x2", "y2"}
    if not required.issubset(a) or not required.issubset(b):
        return 0.0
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


def _recency_score(timestamp: str | None) -> float:
    if not timestamp:
        return 0.0
    try:
        seen_at = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    age_hours = max(0.0, (datetime.now(timezone.utc) - seen_at).total_seconds() / 3600)
    if age_hours > TRACK_LOOKBACK_HOURS:
        return 0.0
    return max(0.0, 1 - (age_hours / TRACK_LOOKBACK_HOURS))


def _blend_embeddings(old: list[float], new: list[float]) -> list[float]:
    return [(o * 0.7) + (n * 0.3) for o, n in zip(old, new)]


def _track_age_hours(timestamp: str | None) -> float:
    if not timestamp:
        return MERGE_TRACK_HOURS + 1
    try:
        seen_at = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        return MERGE_TRACK_HOURS + 1
    return max(0.0, (datetime.now(timezone.utc) - seen_at).total_seconds() / 3600)


def _apply_track_lifecycle(track: dict) -> dict:
    metadata = dict(track.get("metadata") or {})
    age_hours = _track_age_hours(track.get("latest_timestamp"))
    if metadata.get("lifecycle_state") == "merged":
        state = "merged"
    elif age_hours > MERGE_TRACK_HOURS:
        state = "merged"
    elif age_hours > STALE_TRACK_HOURS:
        state = "stale"
    else:
        state = "active"
    metadata["lifecycle_state"] = state
    track["metadata"] = metadata
    track["lifecycle_state"] = state
    return track


def _candidate_match_score(
    detection: dict, embedding: list[float], track: dict
) -> float | None:
    if track.get("lifecycle_state") == "merged":
        return None
    track_embedding = track.get("representative_embedding")
    if not track_embedding:
        return None
    label_match = track.get("label") == detection["label"]
    embedding_score = cosine_similarity(embedding, track_embedding)
    if not label_match and embedding_score < 0.92:
        return None
    iou_score = _bbox_iou(detection["bbox"], track.get("latest_bbox") or {})
    recency_score = _recency_score(track.get("latest_timestamp"))
    stale_penalty = 0.08 if track.get("lifecycle_state") == "stale" else 0.0
    score = (
        (EMBEDDING_WEIGHT * embedding_score)
        + (IOU_WEIGHT * iou_score)
        + (RECENCY_WEIGHT * recency_score)
        - stale_penalty
    )
    if label_match:
        score += 0.05
    return score


def _assign_tracks_to_detections(
    detections_with_embeddings: list[dict], recent_tracks: list[dict]
) -> list[tuple[dict, dict | None, float]]:
    assignments: list[tuple[dict, dict | None, float]] = []
    used_track_ids: set[str] = set()
    for item in sorted(
        detections_with_embeddings,
        key=lambda r: r["detection"]["confidence"],
        reverse=True,
    ):
        detection = item["detection"]
        embedding = item["embedding"]
        best_track, best_score = None, -1.0
        for track in recent_tracks:
            tid = track.get("id")
            if tid in used_track_ids:
                continue
            score = _candidate_match_score(detection, embedding, track)
            if score is None:
                continue
            if score > best_score:
                best_score, best_track = score, track
        if best_track is not None and best_score >= TRACK_ASSOC_THRESHOLD:
            used_track_ids.add(best_track["id"])
            assignments.append((item, best_track, best_score))
        else:
            assignments.append((item, None, best_score))
    return assignments


def _merge_track_attributes(existing: dict, new: dict) -> dict:
    """
    v3 track attribute merging.
    Colours accumulate with vote counting for most-frequent wins.
    Description is updated when non-empty.
    OCR text updates on non-empty results.
    """
    merged = dict(existing)

    # Colour vote counting — most frequently seen colour wins (improvement over v2)
    colour_votes: dict[str, int] = dict(merged.get("colour_votes") or {})
    for colour in new.get("dominant_colors") or []:
        colour_votes[colour] = colour_votes.get(colour, 0) + 1
    merged["colour_votes"] = colour_votes
    # Sorted by vote count, take top 5
    sorted_colours = sorted(colour_votes.items(), key=lambda x: x[1], reverse=True)
    merged["dominant_colors"] = [c for c, _ in sorted_colours[:5]]

    # Open-vocab labels accumulate (only on YOLO path; empty on Florence path)
    existing_ov: list[str] = merged.get("open_vocab_labels") or []
    new_ov: list[str] = new.get("open_vocab_labels") or []
    merged["open_vocab_labels"] = list(dict.fromkeys(existing_ov + new_ov))[:6]

    # OCR: update when non-empty and meaningful (≥4 real word chars).
    # Also clean up legacy noise values (single letters, dashes, dots) from old DB rows.
    import re as _re
    new_ocr = (new.get("ocr_text") or "").strip()
    existing_ocr = (merged.get("ocr_text") or "").strip()
    if new_ocr and _re.search(r'[A-Za-z0-9]{4,}', new_ocr):
        merged["ocr_text"] = new_ocr
    elif not _re.search(r'[A-Za-z0-9]{4,}', existing_ocr):
        # Existing value is also noise — clear it
        merged["ocr_text"] = ""

    # Description: update when non-empty (latest Florence caption wins)
    new_desc = (new.get("description") or "").strip()
    if new_desc:
        merged["description"] = new_desc

    merged["shape_descriptors"] = new.get("shape_descriptors") or merged.get("shape_descriptors") or {}
    merged["context_labels"] = new.get("context_labels") or merged.get("context_labels") or []
    merged["attribute_text"] = new.get("attribute_text") or merged.get("attribute_text") or ""

    return merged


# ── YOLO + Florence merger ────────────────────────────────────────────────────

def _merge_yolo_into_florence(
    florence_dets: list[dict], yolo_dets: list[dict]
) -> list[dict]:
    """
    Merge YOLO detections into Florence detections.
    YOLO detections are added only if they don't overlap significantly with any
    Florence detection (IoU < 0.45). This lets YOLO cover food, clothing, and
    other COCO classes that Florence OD tends to miss (banana, hat, apple, etc.)
    while avoiding double-counting objects Florence already found.
    YOLO-sourced additions are tagged source='yolo_complement'.
    """
    merged = list(florence_dets)
    for yd in yolo_dets:
        overlaps = any(
            _bbox_iou(yd["bbox"], fd["bbox"]) > 0.45 for fd in merged
        )
        if not overlaps:
            yd = dict(yd, source="yolo_complement")
            merged.append(yd)
    return merged


# ── Main entry point ──────────────────────────────────────────────────────────

def index_frame_objects(
    *,
    frame_id: str,
    image_url: str,
    timestamp: str,
    image_bytes: bytes,
    dedup_reason: str = "novel",
) -> list[dict]:
    """
    Index all detected objects in a frame.

    dedup_reason is passed from the dedup pipeline in main.py:
      "novel"         → genuinely new scene; use Florence
      "time_override" → heartbeat; use Florence only if query is active
      "first_frame"   → use Florence

    Returns list of observation dicts for the caller.
    """
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_size = image.size

    # ── Backend darkness gate ────────────────────────────────────────────────
    # The frontend already filters obvious black frames, but the backend applies
    # a stricter check because some frames slip through at low brightness
    # (camera partially covered, room light just turned off, etc.).
    # Running Florence-2 + YOLO on a dark frame returns nothing useful and wastes
    # ~1–2 seconds of GPU compute per frame.
    lum = _mean_luminance(image)
    if lum < _MIN_FRAME_LUMINANCE:
        logger.debug(
            "Frame %s skipped — too dark (luminance=%.1f < %.1f)",
            frame_id, lum, _MIN_FRAME_LUMINANCE,
        )
        metrics.increment("dark_frame_skipped")
        return []

    use_florence = _should_use_florence(dedup_reason)
    use_yolo_path = True  # default

    detections: list[dict] = []

    if use_florence:
        florence_dets = _detect_with_florence(image, image_size)
        # Always also run YOLO to catch food, clothing, and small objects that
        # Florence OD misses (banana, hat, etc. are COCO classes YOLO knows well).
        # Merge YOLO detections that don't overlap with Florence detections (IoU < 0.45).
        yolo_dets = detect_objects(image)
        yolo_merged = _merge_yolo_into_florence(florence_dets, yolo_dets)
        detections = yolo_merged
        if detections:
            use_yolo_path = False  # label as florence-path (mixed) for logging
        # else: both returned nothing → fall through to YOLO-only path below

    if use_yolo_path:
        detections = detect_objects(image)
        if not detections:
            return []

    recent_tracks = [
        _apply_track_lifecycle(t) for t in get_recent_object_tracks(limit=200)
    ]
    for track in recent_tracks:
        if track.get("metadata", {}).get("lifecycle_state") != track.get("lifecycle_state"):
            patch_object_track(track["id"], {"metadata": track["metadata"]})

    detections_with_embeddings = []
    for detection in detections:
        bbox = detection["bbox"]
        crop = image.crop((bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]))
        crop_embedding = embed_pil_image(crop)

        is_yolo_complement = detection.get("source") == "yolo_complement"
        if not use_yolo_path and not is_yolo_complement:
            crop_attrs = _extract_crop_attributes_florence(
                crop, detection, detections, image_size
            )
        else:
            crop_attrs = _extract_crop_attributes_yolo(
                crop, detection, detections, image_size
            )

        detections_with_embeddings.append({
            "detection": detection,
            "embedding": crop_embedding,
            "crop": crop,
            "attributes": crop_attrs,
        })

    assignments = _assign_tracks_to_detections(detections_with_embeddings, recent_tracks)
    observations = []

    for item, matched_track, match_score in assignments:
        detection = item["detection"]
        crop_embedding = item["embedding"]
        bbox = detection["bbox"]
        crop_attrs = item["attributes"]

        base_metadata = {
            "confidence": detection["confidence"],
            "match_score": round(match_score, 4) if match_score >= 0 else None,
            "lifecycle_state": "active",
            "detection_source": detection.get("source", "yolo"),
        }

        if matched_track is None:
            metadata = {**base_metadata, **crop_attrs}
            # Seed colour_votes from initial colours
            metadata["colour_votes"] = {
                c: 1 for c in (crop_attrs.get("dominant_colors") or [])
            }
            # Semantic text embedding of attribute_text stored in metadata JSONB.
            # Used for text-to-text similarity search at retrieval time — no schema
            # change required, the existing metadata column holds the vector as a list.
            attr_text_for_embed = crop_attrs.get("attribute_text", "")
            if attr_text_for_embed:
                try:
                    metadata["text_embedding"] = embed_text_semantic(attr_text_for_embed)
                except Exception:
                    pass  # non-fatal; search will fall back to keyword / CLIP
            track = create_object_track(
                label=detection["label"],
                frame_id=frame_id,
                image_url=image_url,
                timestamp=timestamp,
                bbox=bbox,
                embedding=crop_embedding,
                metadata=metadata,
            )
            recent_tracks.insert(0, {
                **track,
                "representative_embedding": crop_embedding,
                "latest_bbox": bbox,
                "latest_timestamp": timestamp,
                "label": detection["label"],
                "observation_count": 1,
                "lifecycle_state": "active",
            })
        else:
            track = matched_track
            new_count = int(track.get("observation_count") or 0) + 1
            blended_embedding = _blend_embeddings(
                track["representative_embedding"], crop_embedding
            )
            existing_meta = dict(track.get("metadata") or {})
            merged_attrs = _merge_track_attributes(existing_meta, crop_attrs)
            metadata = {**merged_attrs, **base_metadata}
            # Recompute text embedding whenever attribute_text is updated
            attr_text_for_embed = merged_attrs.get("attribute_text", "")
            if attr_text_for_embed:
                try:
                    metadata["text_embedding"] = embed_text_semantic(attr_text_for_embed)
                except Exception:
                    pass
            update_object_track(
                track_id=track["id"],
                frame_id=frame_id,
                image_url=image_url,
                timestamp=timestamp,
                bbox=bbox,
                embedding=blended_embedding,
                observation_count=new_count,
                metadata=metadata,
            )
            track["representative_embedding"] = blended_embedding
            track["latest_bbox"] = bbox
            track["latest_timestamp"] = timestamp
            track["latest_image_url"] = image_url
            track["observation_count"] = new_count
            track["metadata"] = metadata
            track["lifecycle_state"] = "active"

        observation = store_object_observation(
            track_id=track["id"],
            frame_id=frame_id,
            image_url=image_url,
            label=detection["label"],
            confidence=detection["confidence"],
            bbox=bbox,
            embedding=crop_embedding,
            timestamp=timestamp,
            metadata={**base_metadata, **crop_attrs},
        )
        observations.append({
            "track_id": track["id"],
            "label": detection["label"],
            "confidence": detection["confidence"],
            "bbox": bbox,
            "match_score": round(match_score, 4) if match_score >= 0 else None,
            "observation_id": observation["id"],
            "attribute_text": crop_attrs.get("attribute_text", ""),
            "description": crop_attrs.get("description", ""),
            "detection_source": detection.get("source", "yolo"),
        })

    logger.info(
        "Indexed %d object(s) for frame %s (source: %s)",
        len(observations),
        frame_id,
        "florence" if not use_yolo_path else "yolo",
    )
    return observations
