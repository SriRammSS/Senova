import logging
import math
import re
from datetime import datetime, timezone

from services.clip import embed_text, cosine_similarity
from services.open_vocab import score_query_against_attribute_text
from services.query_attributes import parse_query_attributes, attribute_match_score
from services.storage import get_recent_object_tracks, match_object_tracks
from services.text_embeddings import embed_text_semantic

logger = logging.getLogger(__name__)

ATTRIBUTE_WEIGHT = 0.28
ATTR_TEXT_CLIP_WEIGHT = 0.18


def _tokenize(query: str) -> set[str]:
    return {token.strip(" .,!?").lower() for token in query.split() if token.strip(" .,!?")}


def _recency_bonus(timestamp: str | None) -> float:
    """
    Recency bonus — significantly stronger than before so that the most recently
    seen track wins over older fragmented tracks with similar CLIP scores.

    The key insight: a user asking "where is my X" almost always wants the LAST
    known location, not the best-CLIP-matching historical snapshot.
    """
    if not timestamp:
        return 0.0
    try:
        seen_at = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    age_minutes = (datetime.now(timezone.utc) - seen_at).total_seconds() / 60
    if age_minutes <= 5:
        return 0.25   # just seen — very strong boost
    if age_minutes <= 15:
        return 0.18
    if age_minutes <= 30:
        return 0.12
    if age_minutes <= 60:
        return 0.08
    age_hours = age_minutes / 60
    if age_hours <= 6:
        return 0.04
    if age_hours <= 24:
        return 0.01
    return 0.0


def _observation_count_bonus(observation_count: int | None) -> float:
    """
    Bonus for tracks that have been seen many times — they are more reliable
    than single-frame fragmented tracks (obs=1).
    Uses log scale so the bonus grows quickly at low counts but saturates.
    obs=1 → 0.0, obs=3 → 0.03, obs=7 → 0.06, obs=20 → 0.09 (capped at 0.10)
    """
    obs = max(1, int(observation_count or 1))
    return min(0.10, math.log(obs) * 0.05)


def _rerank_by_recency(results: list[dict], margin: float = 0.20) -> list[dict]:
    """
    Within the top results, if tracks have scores within `margin` of each other,
    promote the most recently seen track to first place.

    This is the final guard against CLIP similarity defeating recency for
    "where did I last leave X?" queries — the answer is always the most recent
    sighting, not the visually clearest historical snapshot.
    """
    if len(results) < 2:
        return results

    top_score = results[0]["similarity"]
    threshold = top_score - margin

    tied = [r for r in results if r["similarity"] >= threshold]
    rest  = [r for r in results if r["similarity"] < threshold]

    # Sort the tied group: most recently seen first
    def _ts_key(r: dict) -> str:
        return r.get("timestamp") or ""

    tied.sort(key=_ts_key, reverse=True)
    return tied + rest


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


def _ocr_keyword_bonus(query_tokens: set[str], track: dict) -> float:
    """
    Strong bonus if any query keyword appears in the track's stored OCR text or
    attribute_text. This is the primary signal for brand/product queries like
    "Bueno", "Timberland", "BaByliss" where CLIP image→text similarity alone is weak.
    """
    meta = track.get("metadata") or {}
    ocr = (meta.get("ocr_text") or "").lower()
    attr = (meta.get("attribute_text") or "").lower()
    desc = (meta.get("description") or "").lower()
    combined_text = f"{ocr} {attr} {desc}"

    # Exact token match in stored text
    matched = sum(1 for tok in query_tokens if len(tok) >= 4 and tok in combined_text)
    if matched == 0:
        return 0.0
    # Scale: one word match → +0.25, two+ matches → +0.40 (enough to surface over threshold)
    return min(0.40, 0.25 + (matched - 1) * 0.10)


def _keyword_search(query_tokens: set[str], all_tracks: list[dict]) -> list[dict]:
    """
    Text-keyword search pass that is independent of CLIP embedding similarity.
    Finds tracks whose stored OCR text, attribute_text, or description contains
    a meaningful query keyword (≥4 chars). This catches branded items like
    'Bueno', 'Timberland', 'BaByliss' that CLIP embedding cannot bridge to their
    physical container (e.g. a product wrapper stored as label='book').
    Returns tracks sorted by keyword match count descending, empty if no matches.
    """
    meaningful_tokens = {t for t in query_tokens if len(t) >= 4}
    if not meaningful_tokens:
        return []

    hits = []
    for track in all_tracks:
        if track.get("lifecycle_state") == "merged":
            continue
        meta = track.get("metadata") or {}
        ocr = (meta.get("ocr_text") or "").lower()
        attr = (meta.get("attribute_text") or "").lower()
        desc = (meta.get("description") or "").lower()
        combined = f"{ocr} {attr} {desc}"

        matched = sum(1 for tok in meaningful_tokens if tok in combined)
        if matched == 0:
            continue

        # keyword-only score: 0.25 per match, capped at 0.55
        kw_score = min(0.55, 0.25 * matched)
        recency = _recency_bonus(track.get("latest_timestamp"))
        hits.append(_normalize_track_result(track, kw_score + recency))

    hits.sort(key=lambda x: x["similarity"], reverse=True)
    return hits


def _text_embedding_search(
    query_text_embedding: list[float],
    all_tracks: list[dict],
    threshold: float = 0.35,
) -> list[dict]:
    """
    Semantic text-to-text similarity search using sentence-transformer embeddings
    stored in each track's metadata JSONB (key: 'text_embedding', 384-dim MiniLM).

    Unlike CLIP image→text search, this compares the MEANING of the query against
    the MEANING of the track's attribute_text. This is the missing bridge for queries
    like "chocolate wrapper", "hair trimmer", "boot box" where the stored OCR
    contains the brand name but CLIP's image embedding is too far from the text query.

    Runs entirely in Python — no DB schema change required.
    """
    hits = []
    for track in all_tracks:
        if track.get("lifecycle_state") == "merged":
            continue
        meta = track.get("metadata") or {}
        text_emb = meta.get("text_embedding")
        if not text_emb:
            continue
        try:
            sim = cosine_similarity(query_text_embedding, text_emb)
        except Exception:
            continue
        if sim < threshold:
            continue
        recency = _recency_bonus(track.get("latest_timestamp"))
        hits.append(_normalize_track_result(track, sim + recency))

    hits.sort(key=lambda x: x["similarity"], reverse=True)
    return hits


def search_objects(query: str, match_count: int = 5, match_threshold: float = 0.15) -> list[dict]:
    query_embedding = embed_text(query)                    # CLIP 512-dim (image↔text)
    query_text_embedding = embed_text_semantic(query)      # MiniLM 384-dim (text↔text)
    query_tokens = _tokenize(query)
    query_attrs = parse_query_attributes(query)

    all_recent_tracks = get_recent_object_tracks(limit=500)

    # ── Pass 1: Keyword search (exact OCR/text token match) ─────────────────
    kw_hits = _keyword_search(query_tokens, all_recent_tracks)

    # ── Pass 2: Semantic text embedding search (MiniLM, text↔text) ──────────
    # This finds tracks whose attribute_text meaning is close to the query,
    # even when the object label is generic and CLIP image→text similarity is weak.
    text_hits = _text_embedding_search(query_text_embedding, all_recent_tracks)

    # Collect IDs from text/keyword passes for dedup
    text_hit_map = {h["track_id"]: h for h in text_hits}
    kw_hit_map = {h["track_id"]: h for h in kw_hits}

    try:
        # ── Pass 3: CLIP image→text pgvector ANN search ──────────────────────
        tracks = match_object_tracks(query_embedding, match_count=match_count * 4, match_threshold=match_threshold)
        if tracks:
            scored = []
            seen_ids: set[str] = set()
            for track in tracks:
                tid = track.get("id") or track.get("track_id")
                seen_ids.add(tid)
                meta = track.get("metadata") or {}
                label = (track.get("label") or "").lower()
                label_bonus = 0.14 if label and label in query_tokens else 0.0
                recency_bonus = _recency_bonus(track.get("latest_timestamp"))
                obs_bonus = _observation_count_bonus(track.get("observation_count"))
                attr_bonus = _attribute_score(query_attrs, track) * ATTRIBUTE_WEIGHT
                attr_clip_bonus = _attr_text_clip_score(query, track) * ATTR_TEXT_CLIP_WEIGHT
                ocr_bonus = _ocr_keyword_bonus(query_tokens, track)
                text_emb = meta.get("text_embedding")
                text_sem_bonus = 0.0
                if text_emb:
                    try:
                        text_sim = cosine_similarity(query_text_embedding, text_emb)
                        if text_sim > 0.35:
                            text_sem_bonus = text_sim * 0.25
                    except Exception:
                        pass
                combined = (
                    float(track.get("similarity", 0.0))
                    + label_bonus + recency_bonus + obs_bonus
                    + attr_bonus + attr_clip_bonus + ocr_bonus + text_sem_bonus
                )
                scored.append(_normalize_track_result(track, combined))

            # Inject text-embedding hits not surfaced by CLIP search
            for th in text_hits:
                if th["track_id"] not in seen_ids:
                    scored.append(th)
                    seen_ids.add(th["track_id"])

            # Inject keyword hits not yet in results
            for kw_hit in kw_hits:
                if kw_hit["track_id"] not in seen_ids:
                    scored.append(kw_hit)
                    seen_ids.add(kw_hit["track_id"])

            scored.sort(key=lambda item: item["similarity"], reverse=True)
            # Final pass: within top results, promote most-recently-seen track
            # so "where did I last leave X" always surfaces the latest sighting
            scored = _rerank_by_recency(scored)
            logger.info(
                "Object search: %d CLIP + %d text-emb + %d kw → %d result(s) for query=%r",
                len(tracks), len(text_hits), len(kw_hits), len(scored[:match_count]), query,
            )
            return scored[:match_count]
        logger.warning("RPC object search returned 0 results for query=%r — falling back to Python search", query)
    except Exception as exc:
        logger.warning("RPC object search failed for query=%r (%s) — falling back to Python search", query, exc)

    # ── Python fallback: full scan (CLIP + text-semantic + keyword) ──────────
    scored = []
    seen_ids = set()
    for track in all_recent_tracks:
        if track.get("lifecycle_state") == "merged":
            continue
        embedding = track.get("representative_embedding")
        if not embedding:
            continue
        tid = track.get("id")
        seen_ids.add(tid)
        meta = track.get("metadata") or {}

        clip_score = cosine_similarity(query_embedding, embedding)
        label = (track.get("label") or "").lower()
        label_bonus = 0.14 if label and label in query_tokens else 0.0
        recency_bonus = _recency_bonus(track.get("latest_timestamp"))
        obs_bonus = _observation_count_bonus(track.get("observation_count"))
        attr_bonus = _attribute_score(query_attrs, track) * ATTRIBUTE_WEIGHT
        attr_clip_bonus = _attr_text_clip_score(query, track) * ATTR_TEXT_CLIP_WEIGHT
        ocr_bonus = _ocr_keyword_bonus(query_tokens, track)
        text_emb = meta.get("text_embedding")
        text_sem_bonus = 0.0
        if text_emb:
            try:
                text_sim = cosine_similarity(query_text_embedding, text_emb)
                if text_sim > 0.35:
                    text_sem_bonus = text_sim * 0.25
            except Exception:
                pass
        combined = clip_score + label_bonus + recency_bonus + obs_bonus + attr_bonus + attr_clip_bonus + ocr_bonus + text_sem_bonus

        if combined < match_threshold:
            continue
        scored.append(_normalize_track_result(track, combined))

    # Merge text-embedding and keyword hits not yet scored
    for th in text_hits:
        if th["track_id"] not in seen_ids:
            scored.append(th)
            seen_ids.add(th["track_id"])
    for kw_hit in kw_hits:
        if kw_hit["track_id"] not in seen_ids:
            scored.append(kw_hit)
            seen_ids.add(kw_hit["track_id"])

    scored.sort(key=lambda item: item["similarity"], reverse=True)
    scored = _rerank_by_recency(scored)
    logger.info(
        "Object Python search: %d text-emb + %d kw → %d result(s) for query=%r",
        len(text_hits), len(kw_hits), len(scored[:match_count]), query,
    )
    return scored[:match_count]
