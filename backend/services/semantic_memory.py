import asyncio
import base64
import logging
import os
from collections import Counter
from datetime import datetime, timezone

import httpx

from services.clip import cosine_similarity
from services.storage import (
    get_latest_semantic_memory,
    get_object_observations_for_frames,
    get_recent_semantic_memories,
    get_track_observations_for_window,
    get_unsummarized_frames,
    match_semantic_memories,
    store_semantic_memory,
)
from services.text_embeddings import embed_text_semantic
from services.vision import ANTHROPIC_MODEL, get_anthropic_client

logger = logging.getLogger(__name__)

SEMANTIC_MIN_FRAMES = int(os.getenv("SEMANTIC_MEMORY_MIN_FRAMES", "6"))
SEMANTIC_MAX_FRAMES = int(os.getenv("SEMANTIC_MEMORY_MAX_FRAMES", "12"))
SEMANTIC_REPRESENTATIVE_IMAGES = int(os.getenv("SEMANTIC_MEMORY_REPRESENTATIVE_IMAGES", "4"))
SEMANTIC_MATCH_THRESHOLD = float(os.getenv("SEMANTIC_MEMORY_MATCH_THRESHOLD", "0.18"))


def _detect_media_type(data: bytes) -> str:
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:2] == b"\xff\xd8":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return "image/jpeg"


def _tokenize(text: str) -> set[str]:
    return {token.strip(" .,!?").lower() for token in text.split() if token.strip(" .,!?")}


def _recency_bonus(timestamp: str | None) -> float:
    if not timestamp:
        return 0.0
    try:
        seen_at = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    age_hours = (datetime.now(timezone.utc) - seen_at).total_seconds() / 3600
    if age_hours <= 6:
        return 0.10
    if age_hours <= 24:
        return 0.06
    if age_hours <= 72:
        return 0.03
    return 0.0


def is_recap_query(question: str) -> bool:
    q = question.lower()
    recap_phrases = (
        "what happened",
        "summarize",
        "summary",
        "recap",
        "what have you seen",
        "what did i do",
        "what was i doing",
        "how was my day",
        "earlier today",
        "today so far",
        "this morning",
        "this afternoon",
        "tonight",
        "over the last",
    )
    return any(phrase in q for phrase in recap_phrases)


def _select_representative_frames(frames: list[dict], count: int) -> list[dict]:
    if len(frames) <= count:
        return frames
    selected = []
    seen_ids = set()
    for idx in range(count):
        position = round(idx * (len(frames) - 1) / max(count - 1, 1))
        frame = frames[position]
        if frame["id"] in seen_ids:
            continue
        selected.append(frame)
        seen_ids.add(frame["id"])
    return selected


def _format_window(started_at: str, ended_at: str) -> str:
    start = datetime.fromisoformat(started_at.replace("Z", "+00:00")).astimezone()
    end = datetime.fromisoformat(ended_at.replace("Z", "+00:00")).astimezone()
    return f"{start.strftime('%b %d %I:%M %p').lstrip('0')} to {end.strftime('%I:%M %p').lstrip('0')}"


def _summarize_objects(observations: list[dict], limit: int = 8) -> tuple[list[str], list[str], list[str]]:
    labels = [str(obs.get("label", "")).strip().lower() for obs in observations if obs.get("label")]
    counts = Counter(labels)
    top_labels = [label for label, _ in counts.most_common(limit)]
    labeled_counts = [f"{label} x{count}" for label, count in counts.most_common(limit)]
    track_ids = sorted({str(obs["track_id"]) for obs in observations if obs.get("track_id")})
    return top_labels, labeled_counts, track_ids


def _collect_attribute_summaries(observations: list[dict], limit: int = 6) -> list[str]:
    """Build concise attribute-aware descriptions from observation metadata."""
    track_best: dict[str, dict] = {}
    for obs in observations:
        track_id = str(obs.get("track_id") or "")
        if not track_id:
            continue
        meta = obs.get("metadata") or {}
        attr_text = meta.get("attribute_text") or ""
        ocr_text = meta.get("ocr_text") or ""
        open_vocab = meta.get("open_vocab_labels") or []
        colors = meta.get("dominant_colors") or []
        if not track_best.get(track_id) or attr_text:
            track_best[track_id] = {
                "label": obs.get("label") or "",
                "attr_text": attr_text,
                "ocr_text": ocr_text,
                "open_vocab": open_vocab,
                "colors": colors,
            }

    summaries: list[str] = []
    for info in list(track_best.values())[:limit]:
        parts: list[str] = []
        label = info["label"]
        if info["attr_text"]:
            parts.append(info["attr_text"])
        elif label:
            parts.append(label)
            if info["colors"]:
                parts.insert(0, " ".join(info["colors"][:2]))
        if info["ocr_text"]:
            parts.append(f'(text: "{info["ocr_text"]}")')
        if info["open_vocab"] and info["open_vocab"][0] != label:
            parts.append(f"[likely: {info['open_vocab'][0]}]")
        if parts:
            summaries.append(" ".join(parts))
    return summaries


def _describe_track_activity(observations: list[dict], limit: int = 4) -> list[str]:
    grouped: dict[str, list[dict]] = {}
    for observation in observations:
        track_id = str(observation.get("track_id") or "")
        if not track_id:
            continue
        grouped.setdefault(track_id, []).append(observation)

    descriptions = []
    for track_id, items in grouped.items():
        items = sorted(items, key=lambda item: item.get("timestamp") or "")
        label = items[0].get("label") or "object"
        first_ts = items[0].get("timestamp")
        last_ts = items[-1].get("timestamp")
        first_bbox = items[0].get("bbox") or {}
        last_bbox = items[-1].get("bbox") or {}
        movement = "stayed in roughly the same place"
        if first_bbox and last_bbox:
            delta_x = abs(float(last_bbox.get("x1", 0)) - float(first_bbox.get("x1", 0)))
            delta_y = abs(float(last_bbox.get("y1", 0)) - float(first_bbox.get("y1", 0)))
            if delta_x + delta_y > 220:
                movement = "moved noticeably within the scene"
            elif delta_x + delta_y > 80:
                movement = "shifted position slightly"
        descriptions.append(
            {
                "track_id": track_id,
                "text": (
                    f"{label} observed {len(items)} times from {first_ts} to {last_ts} and {movement}"
                ),
                "count": len(items),
            }
        )

    descriptions.sort(key=lambda item: item["count"], reverse=True)
    return [item["text"] for item in descriptions[:limit]]


def _fallback_summary(frames: list[dict], observations: list[dict]) -> str:
    started_at = frames[0]["timestamp"]
    ended_at = frames[-1]["timestamp"]
    object_labels, object_counts, _ = _summarize_objects(observations)
    if object_counts:
        object_text = ", ".join(object_counts[:5])
        return (
            f"From {_format_window(started_at, ended_at)}, I mostly observed a continuous activity window "
            f"with recurring objects such as {object_text}. This looks like a single recent episode rather than "
            f"isolated moments."
        )
    if object_labels:
        return f"From {_format_window(started_at, ended_at)}, I observed a recent episode involving {', '.join(object_labels[:5])}."
    return f"From {_format_window(started_at, ended_at)}, I observed a recent continuous activity period."


async def _generate_summary_text(frames: list[dict], observations: list[dict]) -> str:
    started_at = frames[0]["timestamp"]
    ended_at = frames[-1]["timestamp"]
    top_labels, labeled_counts, _ = _summarize_objects(observations)
    track_activity = _describe_track_activity(observations)
    attr_summaries = _collect_attribute_summaries(observations)
    representatives = _select_representative_frames(frames, SEMANTIC_REPRESENTATIVE_IMAGES)

    attr_text = "; ".join(attr_summaries) if attr_summaries else "none"
    content: list[dict] = [
        {
            "type": "text",
            "text": (
                "You are writing an episodic semantic memory for Senova, a wearable memory assistant.\n\n"
                f"Time window: {_format_window(started_at, ended_at)}\n"
                f"Stored frames in this window: {len(frames)}\n"
                f"Detected object signals: {', '.join(labeled_counts) if labeled_counts else 'none'}\n"
                f"Object attribute descriptions: {attr_text}\n\n"
                f"Tracked object activity: {'; '.join(track_activity) if track_activity else 'no sustained track activity'}\n\n"
                "Write a short semantic memory in 2 to 4 sentences. Focus on what the user was likely doing, "
                "where it likely happened, notable objects (including their colors and specific types if available), "
                "and any meaningful progression across the window. "
                "If an object has readable text or a specific color noted in the attributes, include that detail. "
                "If an object appears repeatedly or seems to move, mention that in natural language. "
                "Be concrete but appropriately uncertain when needed. Use plain ASCII only. "
                "Do not say frame, image, photo, clip, or camera."
            ),
        }
    ]

    try:
        async with httpx.AsyncClient(timeout=10.0) as http:
            loaded = 0
            for frame in representatives:
                response = await http.get(frame["image_url"])
                if response.status_code != 200:
                    continue
                content.append(
                    {
                        "type": "text",
                        "text": f"Observation {loaded + 1} at {frame['timestamp']}",
                    }
                )
                content.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": _detect_media_type(response.content),
                            "data": base64.b64encode(response.content).decode("utf-8"),
                        },
                    }
                )
                loaded += 1

        client = get_anthropic_client()
        response = await client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=180,
            messages=[{"role": "user", "content": content}],
        )
        text = response.content[0].text.strip()
        return text or _fallback_summary(frames, observations)
    except Exception as exc:
        logger.warning("Semantic memory summary generation failed, using fallback: %s", exc)
        return _fallback_summary(frames, observations)


async def maybe_create_semantic_memory() -> dict | None:
    latest = await asyncio.to_thread(get_latest_semantic_memory)
    after_timestamp = latest.get("ended_at") if latest else None
    frames = await asyncio.to_thread(get_unsummarized_frames, after_timestamp, SEMANTIC_MAX_FRAMES)
    if len(frames) < SEMANTIC_MIN_FRAMES:
        return None

    frame_ids = [str(frame["id"]) for frame in frames]
    observations = await asyncio.to_thread(get_object_observations_for_frames, frame_ids)
    summary_text = await _generate_summary_text(frames, observations)
    summary_embedding = await asyncio.to_thread(embed_text_semantic, summary_text)
    object_labels, _, track_ids = _summarize_objects(observations)
    representative_frames = _select_representative_frames(frames, SEMANTIC_REPRESENTATIVE_IMAGES)
    track_observations = await asyncio.to_thread(
        get_track_observations_for_window,
        frames[0]["timestamp"],
        frames[-1]["timestamp"],
        300,
    )
    object_episode_summary = _describe_track_activity(track_observations, limit=6)

    attr_summaries = _collect_attribute_summaries(observations)
    return await asyncio.to_thread(
        store_semantic_memory,
        started_at=frames[0]["timestamp"],
        ended_at=frames[-1]["timestamp"],
        summary_text=summary_text,
        summary_embedding=summary_embedding,
        frame_count=len(frames),
        representative_frame_ids=[frame["id"] for frame in representative_frames],
        representative_image_urls=[frame["image_url"] for frame in representative_frames],
        object_labels=object_labels,
        metadata={
            "source": "arbitrary_object_retrieval",
            "object_track_ids": track_ids,
            "object_signal_count": len(observations),
            "object_episode_summary": object_episode_summary,
            "object_attribute_summaries": attr_summaries,
        },
    )


def search_semantic_memories(query: str, match_count: int = 5, match_threshold: float = SEMANTIC_MATCH_THRESHOLD) -> list[dict]:
    query_embedding = embed_text_semantic(query)
    query_tokens = _tokenize(query)

    try:
        records = match_semantic_memories(query_embedding, match_count=match_count * 2, match_threshold=match_threshold)
    except Exception as exc:
        logger.warning("Semantic memory RPC failed, using Python fallback: %s", exc)
        records = []

    if not records:
        fallback_records = get_recent_semantic_memories(limit=50)
        for memory in fallback_records:
            embedding = memory.get("summary_embedding")
            if not embedding:
                continue
            similarity = cosine_similarity(query_embedding, embedding)
            if similarity < match_threshold:
                continue
            memory["similarity"] = round(float(similarity), 4)
        records = [memory for memory in fallback_records if memory.get("similarity") is not None]

    normalized = []
    for memory in records:
        labels = [str(label).lower() for label in memory.get("object_labels") or []]
        meta = memory.get("metadata") or {}
        label_bonus = 0.03 if any(token in labels for token in query_tokens) else 0.0
        recency_bonus = _recency_bonus(memory.get("ended_at"))

        # Attribute-aware scoring: check stored attribute summaries for color/packaging/OCR matches
        attr_bonus = 0.0
        attr_summaries: list[str] = meta.get("object_attribute_summaries") or []
        combined_attrs = " ".join(attr_summaries).lower()
        if combined_attrs:
            for token in query_tokens:
                if len(token) > 3 and token in combined_attrs:
                    attr_bonus = min(attr_bonus + 0.04, 0.12)

        score = round(float(memory.get("similarity", 0.0)) + label_bonus + recency_bonus + attr_bonus, 4)
        normalized.append(
            {
                "id": memory.get("id"),
                "started_at": memory.get("started_at"),
                "ended_at": memory.get("ended_at"),
                "summary_text": memory.get("summary_text"),
                "frame_count": memory.get("frame_count", 0),
                "representative_frame_ids": memory.get("representative_frame_ids") or [],
                "representative_image_urls": memory.get("representative_image_urls") or [],
                "object_labels": memory.get("object_labels") or [],
                "metadata": meta,
                "similarity": score,
                "source": "semantic_memory",
            }
        )

    normalized.sort(key=lambda item: item["similarity"], reverse=True)
    return normalized[:match_count]
