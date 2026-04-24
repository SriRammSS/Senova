import os
import json
from datetime import datetime, timezone
from supabase import create_client, Client

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

BUCKET_NAME = "frame-images"

_client: Client | None = None


def get_client() -> Client:
    global _client
    if _client is None:
        _client = create_client(SUPABASE_URL, SUPABASE_KEY)
    return _client


def _parse_vector(raw_value):
    if isinstance(raw_value, str):
        try:
            return json.loads(raw_value)
        except json.JSONDecodeError:
            return None
    return raw_value


def _normalize_track_state(row: dict) -> str:
    metadata = row.get("metadata") or {}
    lifecycle_state = metadata.get("lifecycle_state")
    if lifecycle_state == "merged":
        return "merged"

    latest_timestamp = row.get("latest_timestamp")
    if not latest_timestamp:
        return lifecycle_state or "active"
    try:
        seen_at = datetime.fromisoformat(str(latest_timestamp).replace("Z", "+00:00"))
    except ValueError:
        return lifecycle_state or "active"

    age_hours = max(0.0, (datetime.now(timezone.utc) - seen_at).total_seconds() / 3600)
    if age_hours > 24:
        return "stale"
    return lifecycle_state or "active"


def _normalize_object_track(row: dict) -> dict:
    normalized = dict(row)
    normalized["representative_embedding"] = _parse_vector(normalized.get("representative_embedding"))
    normalized["metadata"] = normalized.get("metadata") or {}
    normalized["lifecycle_state"] = _normalize_track_state(normalized)
    return normalized


def upload_frame(image_bytes: bytes) -> tuple[str, str]:
    """Upload a frame to Supabase Storage. Returns (public_url, iso_timestamp)."""
    client = get_client()
    now = datetime.now(timezone.utc)
    timestamp_tag = now.strftime("%Y%m%dT%H%M%S_%f")
    file_name = f"frame_{timestamp_tag}.jpg"
    file_path = f"frames/{file_name}"

    response = client.storage.from_(BUCKET_NAME).upload(
        path=file_path,
        file=image_bytes,
        file_options={"content-type": "image/jpeg"},
    )
    # supabase-py returns an error dict on failure instead of raising
    if isinstance(response, dict) and response.get("error"):
        raise RuntimeError(f"Storage upload failed: {response['error']}")

    public_url = client.storage.from_(BUCKET_NAME).get_public_url(file_path)
    # Some supabase-py versions emit a double slash and/or trailing '?' — clean both.
    public_url = public_url.replace("//storage/", "/storage/").rstrip("?").rstrip("&")
    return public_url, now.isoformat()


def store_frame_record(image_url: str, embedding: list[float], timestamp: str) -> dict:
    """Insert a frame record into the frames table with both current and legacy fields."""
    client = get_client()
    result = (
        client.table("frames")
        .insert({
            "image_path": image_url,
            "created_at": timestamp,
            "image_url": image_url,
            "embedding": embedding,
            "timestamp": timestamp,
        })
        .execute()
    )
    return result.data[0]


def get_latest_frame() -> dict | None:
    """Get the most recently stored frame."""
    client = get_client()
    result = (
        client.table("frames")
        .select("id, image_url, timestamp")
        .order("timestamp", desc=True)
        .limit(1)
        .execute()
    )
    return result.data[0] if result.data else None


def get_recent_frame_embeddings(limit: int = 24) -> list[dict]:
    """Fetch the most recent stored frame timestamps and embeddings for dedup warm state."""
    client = get_client()
    result = (
        client.table("frames")
        .select("timestamp, embedding")
        .order("timestamp", desc=True)
        .limit(limit)
        .execute()
    )

    frames = []
    for row in result.data or []:
        embedding = row.get("embedding")
        if isinstance(embedding, str):
            try:
                embedding = json.loads(embedding)
            except json.JSONDecodeError:
                embedding = None
        frames.append(
            {
                "timestamp": row.get("timestamp"),
                "embedding": embedding,
            }
        )
    return frames


def get_recent_object_tracks(limit: int = 200) -> list[dict]:
    client = get_client()
    result = (
        client.table("object_tracks")
        .select(
            "id, label, latest_frame_id, latest_image_url, latest_timestamp, "
            "latest_bbox, representative_embedding, observation_count, metadata"
        )
        .order("updated_at", desc=True)
        .limit(limit)
        .execute()
    )

    return [_normalize_object_track(row) for row in (result.data or [])]


def get_object_track(track_id: str) -> dict | None:
    client = get_client()
    result = (
        client.table("object_tracks")
        .select(
            "id, label, latest_frame_id, latest_image_url, latest_timestamp, "
            "latest_bbox, representative_embedding, observation_count, metadata, created_at, updated_at"
        )
        .eq("id", track_id)
        .limit(1)
        .execute()
    )
    if not result.data:
        return None
    return _normalize_object_track(result.data[0])


def create_object_track(
    *,
    label: str,
    frame_id: str,
    image_url: str,
    timestamp: str,
    bbox: dict,
    embedding: list[float],
    metadata: dict | None = None,
) -> dict:
    client = get_client()
    result = (
        client.table("object_tracks")
        .insert(
            {
                "label": label,
                "latest_frame_id": frame_id,
                "latest_image_url": image_url,
                "latest_timestamp": timestamp,
                "latest_bbox": bbox,
                "representative_embedding": embedding,
                "observation_count": 1,
                "metadata": metadata or {},
            }
        )
        .execute()
    )
    return _normalize_object_track(result.data[0])


def update_object_track(
    *,
    track_id: str,
    frame_id: str,
    image_url: str,
    timestamp: str,
    bbox: dict,
    embedding: list[float],
    observation_count: int,
    metadata: dict | None = None,
):
    client = get_client()
    (
        client.table("object_tracks")
        .update(
            {
                "latest_frame_id": frame_id,
                "latest_image_url": image_url,
                "latest_timestamp": timestamp,
                "latest_bbox": bbox,
                "representative_embedding": embedding,
                "observation_count": observation_count,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "metadata": metadata or {},
            }
        )
        .eq("id", track_id)
        .execute()
    )


def patch_object_track(track_id: str, fields: dict) -> dict | None:
    client = get_client()
    result = (
        client.table("object_tracks")
        .update(fields)
        .eq("id", track_id)
        .execute()
    )
    if not result.data:
        return None
    return _normalize_object_track(result.data[0])


def store_object_observation(
    *,
    track_id: str,
    frame_id: str,
    image_url: str,
    label: str,
    confidence: float,
    bbox: dict,
    embedding: list[float],
    timestamp: str,
    metadata: dict | None = None,
) -> dict:
    client = get_client()
    result = (
        client.table("object_observations")
        .insert(
            {
                "track_id": track_id,
                "frame_id": frame_id,
                "image_url": image_url,
                "label": label,
                "confidence": confidence,
                "bbox": bbox,
                "embedding": embedding,
                "timestamp": timestamp,
                "metadata": metadata or {},
            }
        )
        .execute()
    )
    return result.data[0]


def get_track_observations(track_ids: list[str], limit: int = 200) -> list[dict]:
    if not track_ids:
        return []
    client = get_client()
    result = (
        client.table("object_observations")
        .select("id, track_id, frame_id, image_url, label, confidence, bbox, timestamp, metadata")
        .in_("track_id", track_ids)
        .order("timestamp", desc=False)
        .limit(limit)
        .execute()
    )
    return result.data or []


def get_track_observations_for_window(started_at: str, ended_at: str, limit: int = 300) -> list[dict]:
    client = get_client()
    result = (
        client.table("object_observations")
        .select("id, track_id, frame_id, image_url, label, confidence, bbox, timestamp, metadata")
        .gte("timestamp", started_at)
        .lte("timestamp", ended_at)
        .order("timestamp", desc=False)
        .limit(limit)
        .execute()
    )
    return result.data or []


def match_object_tracks(query_embedding: list[float], match_count: int = 5, match_threshold: float = 0.18) -> list[dict]:
    client = get_client()
    result = client.rpc(
        "match_object_tracks",
        {
            "query_embedding": str(query_embedding),
            "match_threshold": match_threshold,
            "match_count": match_count,
        },
    ).execute()
    return [_normalize_object_track(row) for row in (result.data or [])]


def get_object_counts() -> dict:
    client = get_client()
    tracks = client.table("object_tracks").select("id", count="exact").limit(1).execute()
    observations = client.table("object_observations").select("id", count="exact").limit(1).execute()
    summaries = client.table("semantic_memories").select("id", count="exact").limit(1).execute()
    return {
        "tracks": tracks.count or 0,
        "observations": observations.count or 0,
        "semantic_memories": summaries.count or 0,
    }


def get_recent_frames(limit: int = 12) -> list[dict]:
    client = get_client()
    result = (
        client.table("frames")
        .select("id, timestamp, image_url")
        .order("timestamp", desc=True)
        .limit(limit)
        .execute()
    )
    return list(reversed(result.data or []))


def get_unsummarized_frames(after_timestamp: str | None = None, limit: int = 12) -> list[dict]:
    client = get_client()
    query = client.table("frames").select("id, timestamp, image_url")
    if after_timestamp:
        query = query.gt("timestamp", after_timestamp)
    result = query.order("timestamp", desc=False).limit(limit).execute()
    return result.data or []


def store_semantic_memory(
    *,
    started_at: str,
    ended_at: str,
    summary_text: str,
    summary_embedding: list[float],
    frame_count: int,
    representative_frame_ids: list[str],
    representative_image_urls: list[str],
    object_labels: list[str],
    metadata: dict | None = None,
) -> dict:
    client = get_client()
    result = (
        client.table("semantic_memories")
        .insert(
            {
                "started_at": started_at,
                "ended_at": ended_at,
                "summary_text": summary_text,
                "summary_embedding": summary_embedding,
                "frame_count": frame_count,
                "representative_frame_ids": representative_frame_ids,
                "representative_image_urls": representative_image_urls,
                "object_labels": object_labels,
                "metadata": metadata or {},
            }
        )
        .execute()
    )
    return result.data[0]


def get_latest_semantic_memory() -> dict | None:
    client = get_client()
    result = (
        client.table("semantic_memories")
        .select(
            "id, started_at, ended_at, summary_text, frame_count, "
            "representative_frame_ids, representative_image_urls, object_labels, metadata"
        )
        .order("ended_at", desc=True)
        .limit(1)
        .execute()
    )
    return result.data[0] if result.data else None


def get_recent_semantic_memories(limit: int = 20) -> list[dict]:
    client = get_client()
    result = (
        client.table("semantic_memories")
        .select(
            "id, started_at, ended_at, summary_text, summary_embedding, frame_count, "
            "representative_frame_ids, representative_image_urls, object_labels, metadata"
        )
        .order("ended_at", desc=True)
        .limit(limit)
        .execute()
    )
    memories = []
    for row in result.data or []:
        embedding = row.get("summary_embedding")
        if isinstance(embedding, str):
            try:
                embedding = json.loads(embedding)
            except json.JSONDecodeError:
                embedding = None
        row["summary_embedding"] = embedding
        memories.append(row)
    return memories


def get_object_observations_for_frames(frame_ids: list[str]) -> list[dict]:
    if not frame_ids:
        return []
    client = get_client()
    result = (
        client.table("object_observations")
        .select("track_id, frame_id, label, confidence, timestamp, metadata")
        .in_("frame_id", frame_ids)
        .order("timestamp", desc=False)
        .execute()
    )
    return result.data or []


def match_semantic_memories(query_embedding: list[float], match_count: int = 5, match_threshold: float = 0.15) -> list[dict]:
    client = get_client()
    result = client.rpc(
        "match_semantic_memories",
        {
            "query_embedding": str(query_embedding),
            "match_threshold": match_threshold,
            "match_count": match_count,
        },
    ).execute()
    return result.data or []
