import os
import json
from collections import deque
from datetime import datetime, timezone

from services.clip import cosine_similarity

WINDOW_SIZE = int(os.getenv("DEDUP_WINDOW_SIZE", "24"))
SIMILARITY_THRESHOLD = float(os.getenv("DEDUP_THRESHOLD", "0.95"))
FORCE_STORE_INTERVAL_SECONDS = int(os.getenv("DEDUP_FORCE_STORE_SECONDS", "20"))

_recent_frames = deque(maxlen=WINDOW_SIZE)


def _parse_timestamp(timestamp: str | None) -> datetime | None:
    if not timestamp:
        return None
    try:
        return datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        return None


def _normalize_embedding(raw_embedding):
    if raw_embedding is None:
        return None
    if isinstance(raw_embedding, str):
        try:
            return json.loads(raw_embedding)
        except json.JSONDecodeError:
            return None
    return raw_embedding


def warm_state(frames: list[dict]) -> int:
    """Warm the dedup cache from the most recent stored frame rows."""
    _recent_frames.clear()

    ordered_frames = sorted(
        frames,
        key=lambda frame: frame.get("timestamp") or "",
    )
    for frame in ordered_frames:
        embedding = _normalize_embedding(frame.get("embedding"))
        if embedding is None:
            continue
        _recent_frames.append(
            {
                "embedding": embedding,
                "timestamp": frame.get("timestamp"),
            }
        )

    return len(_recent_frames)


def reset_state():
    _recent_frames.clear()


def remember_frame(embedding: list[float], timestamp: str):
    _recent_frames.append(
        {
            "embedding": embedding,
            "timestamp": timestamp,
        }
    )


def should_store_frame(embedding: list[float], timestamp: str | None = None) -> tuple[bool, float | None, str]:
    """
    Decide whether a new frame is novel enough to store.

    Returns:
      (should_store, max_similarity, reason)
    """
    if not _recent_frames:
        return True, None, "first_frame"

    similarities = [
        cosine_similarity(embedding, frame["embedding"])
        for frame in _recent_frames
    ]
    max_similarity = max(similarities)

    if max_similarity <= SIMILARITY_THRESHOLD:
        return True, max_similarity, "novel"

    candidate_time = _parse_timestamp(timestamp) or datetime.now(timezone.utc)
    newest_seen = _parse_timestamp(_recent_frames[-1].get("timestamp"))
    if newest_seen is not None:
        age_seconds = (candidate_time - newest_seen).total_seconds()
        if age_seconds >= FORCE_STORE_INTERVAL_SECONDS:
            return True, max_similarity, "time_override"

    return False, max_similarity, "duplicate_window"
