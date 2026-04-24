import logging
from datetime import datetime, timezone

from services.clip import embed_text, cosine_similarity
from services.open_vocab import score_query_against_attribute_text
from services.query_attributes import parse_query_attributes, attribute_match_score
from services.storage import get_recent_object_tracks, match_object_tracks

logger = logging.getLogger(__name__)

ATTRIBUTE_WEIGHT = 0.28
ATTR_TEXT_CLIP_WEIGHT = 0.18


def _tokenize(query: str) -> set[str]:
    return {token.strip(" .,!?").lower() for token in query.split() if token.strip(" .,!?")}


def _recency_bonus(timestamp: str | None) -> float:
    if not timestamp:
        return 0.0
    try:
        seen_at = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    age_hours = (datetime.now(timezone.utc) - seen_at).total_seconds() / 3600
    if age_hours <= 1:
        return 0.08
    if age_hours <= 6:
        return 0.05
    if age_hours <= 24:
        return 0.02
    return 0.0


def _normalize_track_result(track: dict, score: float) -> dict:
    meta = track.get("metadata") or {}
    return {
        "track_id": track["id"],
        "label": track.get("label"),
        "frame_id": track.get("latest_frame_id"),
        "image_url": track.get("latest_image_url"),
        "timestamp": track.get("latest_timestamp"),
        "bbox": track.get("latest_bbox") or {},
        "observation_count": track.get("observation_count", 1),
        "similarity": round(float(score), 4),
        "source": "object_track",
        "lifecycle_state": track.get("lifecycle_state") or "active",
        "metadata": meta,
        # Promote attribute fields to top level for reranker access
        "dominant_colors": meta.get("dominant_colors") or [],
        "shape_descriptors": meta.get("shape_descriptors") or {},
        "context_labels": meta.get("context_labels") or [],
        "attribute_text": meta.get("attribute_text") or "",
        "ocr_text": meta.get("ocr_text") or "",
        "open_vocab_labels": meta.get("open_vocab_labels") or [],
    }


def _attribute_score(query_attrs: dict, track: dict) -> float:
    """Score a track against parsed query attributes using stored metadata."""
    meta = track.get("metadata") or {}
    track_attrs = {
        "label": track.get("label") or "",
        "dominant_colors": meta.get("dominant_colors") or [],
        "shape_descriptors": meta.get("shape_descriptors") or {},
        "context_labels": meta.get("context_labels") or [],
        "attribute_text": meta.get("attribute_text") or "",
        "ocr_text": meta.get("ocr_text") or "",
        "open_vocab_labels": meta.get("open_vocab_labels") or [],
    }
    return attribute_match_score(query_attrs, track_attrs)


def _attr_text_clip_score(query: str, track: dict) -> float:
    """CLIP similarity between query text and stored attribute_text."""
    meta = track.get("metadata") or {}
    attr_text = meta.get("attribute_text") or ""
    if not attr_text:
        return 0.0
    return score_query_against_attribute_text(query, attr_text)


def search_objects(query: str, match_count: int = 5, match_threshold: float = 0.15) -> list[dict]:
    query_embedding = embed_text(query)
    query_tokens = _tokenize(query)
    query_attrs = parse_query_attributes(query)

    try:
        tracks = match_object_tracks(query_embedding, match_count=match_count * 4, match_threshold=match_threshold)
        if tracks:
            scored = []
            for track in tracks:
                label = (track.get("label") or "").lower()
                label_bonus = 0.14 if label and label in query_tokens else 0.0
                recency_bonus = _recency_bonus(track.get("latest_timestamp"))
                attr_bonus = _attribute_score(query_attrs, track) * ATTRIBUTE_WEIGHT
                attr_clip_bonus = _attr_text_clip_score(query, track) * ATTR_TEXT_CLIP_WEIGHT
                combined = float(track.get("similarity", 0.0)) + label_bonus + recency_bonus + attr_bonus + attr_clip_bonus
                scored.append(_normalize_track_result(track, combined))
            scored.sort(key=lambda item: item["similarity"], reverse=True)
            logger.info(
                "Object RPC search returned %d result(s) for query=%r", len(scored[:match_count]), query
            )
            return scored[:match_count]
        logger.warning("RPC object search returned 0 results for query=%r — falling back to Python search", query)
    except Exception as exc:
        logger.warning("RPC object search failed for query=%r (%s) — falling back to Python search", query, exc)

    tracks = get_recent_object_tracks(limit=500)
    scored = []
    for track in tracks:
        if track.get("lifecycle_state") == "merged":
            continue
        embedding = track.get("representative_embedding")
        if not embedding:
            continue

        clip_score = cosine_similarity(query_embedding, embedding)
        label = (track.get("label") or "").lower()
        label_bonus = 0.14 if label and label in query_tokens else 0.0
        recency_bonus = _recency_bonus(track.get("latest_timestamp"))
        attr_bonus = _attribute_score(query_attrs, track) * ATTRIBUTE_WEIGHT
        attr_clip_bonus = _attr_text_clip_score(query, track) * ATTR_TEXT_CLIP_WEIGHT
        combined = clip_score + label_bonus + recency_bonus + attr_bonus + attr_clip_bonus

        if combined < match_threshold:
            continue

        scored.append(_normalize_track_result(track, combined))

    scored.sort(key=lambda item: item["similarity"], reverse=True)
    logger.info("Object Python search returned %d result(s) for query=%r", len(scored[:match_count]), query)
    return scored[:match_count]
