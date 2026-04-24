import io
import logging
import os
from datetime import datetime, timezone

from PIL import Image

from services.clip import embed_pil_image, cosine_similarity
from services.object_attributes import extract_attributes
from services.object_detector import detect_objects
from services.object_ocr import extract_ocr_text
from services.open_vocab import generate_open_vocab_labels
from services.storage import (
    create_object_track,
    get_recent_object_tracks,
    patch_object_track,
    store_object_observation,
    update_object_track,
)

logger = logging.getLogger(__name__)

TRACK_LOOKBACK_HOURS = int(os.getenv("OBJECT_TRACK_LOOKBACK_HOURS", "24"))
TRACK_ASSOC_THRESHOLD = float(os.getenv("OBJECT_TRACK_ASSOC_THRESHOLD", "0.68"))
EMBEDDING_WEIGHT = float(os.getenv("OBJECT_TRACK_EMBEDDING_WEIGHT", "0.65"))
IOU_WEIGHT = float(os.getenv("OBJECT_TRACK_IOU_WEIGHT", "0.25"))
RECENCY_WEIGHT = float(os.getenv("OBJECT_TRACK_RECENCY_WEIGHT", "0.10"))
STALE_TRACK_HOURS = float(os.getenv("OBJECT_TRACK_STALE_HOURS", "24"))
MERGE_TRACK_HOURS = float(os.getenv("OBJECT_TRACK_MERGE_HOURS", "72"))


def _bbox_iou(a: dict, b: dict) -> float:
    required_keys = {"x1", "y1", "x2", "y2"}
    if not required_keys.issubset(a) or not required_keys.issubset(b):
        return 0.0
    ax1, ay1, ax2, ay2 = a["x1"], a["y1"], a["x2"], a["y2"]
    bx1, by1, bx2, by2 = b["x1"], b["y1"], b["x2"], b["y2"]

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0

    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter_area / (area_a + area_b - inter_area)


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


def _blend_embeddings(old_embedding: list[float], new_embedding: list[float]) -> list[float]:
    return [
        (old_value * 0.7) + (new_value * 0.3)
        for old_value, new_value in zip(old_embedding, new_embedding)
    ]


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
        lifecycle_state = "merged"
    elif age_hours > MERGE_TRACK_HOURS:
        lifecycle_state = "merged"
    elif age_hours > STALE_TRACK_HOURS:
        lifecycle_state = "stale"
    else:
        lifecycle_state = "active"
    metadata["lifecycle_state"] = lifecycle_state
    track["metadata"] = metadata
    track["lifecycle_state"] = lifecycle_state
    return track


def _candidate_match_score(detection: dict, embedding: list[float], track: dict) -> float | None:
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


def _assign_tracks_to_detections(detections_with_embeddings: list[dict], recent_tracks: list[dict]) -> list[tuple[dict, dict | None, float]]:
    assignments: list[tuple[dict, dict | None, float]] = []
    used_track_ids: set[str] = set()

    for item in sorted(detections_with_embeddings, key=lambda row: row["detection"]["confidence"], reverse=True):
        detection = item["detection"]
        embedding = item["embedding"]
        best_track = None
        best_score = -1.0
        for track in recent_tracks:
            track_id = track.get("id")
            if track_id in used_track_ids:
                continue
            score = _candidate_match_score(detection, embedding, track)
            if score is None:
                continue
            if score > best_score:
                best_score = score
                best_track = track

        if best_track is not None and best_score >= TRACK_ASSOC_THRESHOLD:
            used_track_ids.add(best_track["id"])
            assignments.append((item, best_track, best_score))
        else:
            assignments.append((item, None, best_score))

    return assignments


def _extract_crop_attributes(
    crop: Image.Image,
    detection: dict,
    all_detections: list[dict],
    image_size: tuple[int, int],
) -> dict:
    """Extract rich attributes for a single object crop. Runs OCR and open-vocab labeling."""
    ocr_text = extract_ocr_text(crop)
    attrs = extract_attributes(crop, detection, all_detections, image_size, ocr_text)
    open_vocab = generate_open_vocab_labels(crop, detection["label"])
    attrs["open_vocab_labels"] = open_vocab
    return attrs


def _merge_track_attributes(existing_attrs: dict, new_attrs: dict) -> dict:
    """
    Merge new attributes into existing track attributes.
    Colors and context labels accumulate; OCR text is updated if non-empty.
    """
    merged = dict(existing_attrs)

    existing_colors: list[str] = merged.get("dominant_colors") or []
    new_colors: list[str] = new_attrs.get("dominant_colors") or []
    all_colors = list(dict.fromkeys(existing_colors + new_colors))
    merged["dominant_colors"] = all_colors[:5]

    existing_ov: list[str] = merged.get("open_vocab_labels") or []
    new_ov: list[str] = new_attrs.get("open_vocab_labels") or []
    merged["open_vocab_labels"] = list(dict.fromkeys(existing_ov + new_ov))[:6]

    new_ocr = (new_attrs.get("ocr_text") or "").strip()
    if new_ocr:
        merged["ocr_text"] = new_ocr

    merged["shape_descriptors"] = new_attrs.get("shape_descriptors") or merged.get("shape_descriptors") or {}
    merged["context_labels"] = new_attrs.get("context_labels") or merged.get("context_labels") or []
    merged["attribute_text"] = new_attrs.get("attribute_text") or merged.get("attribute_text") or ""

    return merged


def index_frame_objects(*, frame_id: str, image_url: str, timestamp: str, image_bytes: bytes) -> list[dict]:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_size = image.size
    detections = detect_objects(image)
    if not detections:
        return []

    recent_tracks = [_apply_track_lifecycle(track) for track in get_recent_object_tracks(limit=200)]
    for track in recent_tracks:
        if track.get("metadata", {}).get("lifecycle_state") != track.get("lifecycle_state"):
            patch_object_track(track["id"], {"metadata": track["metadata"]})

    detections_with_embeddings = []
    for detection in detections:
        bbox = detection["bbox"]
        crop = image.crop((bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]))
        crop_embedding = embed_pil_image(crop)
        crop_attrs = _extract_crop_attributes(crop, detection, detections, image_size)
        detections_with_embeddings.append(
            {
                "detection": detection,
                "embedding": crop_embedding,
                "crop": crop,
                "attributes": crop_attrs,
            }
        )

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
        }

        if matched_track is None:
            metadata = {**base_metadata, **crop_attrs}
            track = create_object_track(
                label=detection["label"],
                frame_id=frame_id,
                image_url=image_url,
                timestamp=timestamp,
                bbox=bbox,
                embedding=crop_embedding,
                metadata=metadata,
            )
            recent_tracks.insert(
                0,
                {
                    **track,
                    "representative_embedding": crop_embedding,
                    "latest_bbox": bbox,
                    "latest_timestamp": timestamp,
                    "label": detection["label"],
                    "observation_count": 1,
                    "lifecycle_state": "active",
                },
            )
        else:
            track = matched_track
            new_count = int(track.get("observation_count") or 0) + 1
            blended_embedding = _blend_embeddings(track["representative_embedding"], crop_embedding)
            existing_meta = dict(track.get("metadata") or {})
            merged_attrs = _merge_track_attributes(existing_meta, crop_attrs)
            metadata = {**merged_attrs, **base_metadata}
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
        observations.append(
            {
                "track_id": track["id"],
                "label": detection["label"],
                "confidence": detection["confidence"],
                "bbox": bbox,
                "match_score": round(match_score, 4) if match_score >= 0 else None,
                "observation_id": observation["id"],
                "attribute_text": crop_attrs.get("attribute_text", ""),
            }
        )

    logger.info("Indexed %d object(s) for frame %s", len(observations), frame_id)
    return observations
