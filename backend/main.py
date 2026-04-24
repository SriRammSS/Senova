import os
import json
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from dotenv import load_dotenv

load_dotenv()

from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

import services.metrics as _metrics_service
from services.clip import embed_image
from services.dedup import should_store_frame, remember_frame, reset_state, warm_state, WINDOW_SIZE
from services.object_memory import index_frame_objects, mark_query_active
from services.object_search import search_objects
from services.query_attributes import parse_query_attributes, attribute_match_score
from services.open_vocab import score_query_against_attribute_text
from services.conversation_context import (
    merge_context_frame,
    merge_context_memory,
    rank_conversation_context,
)
from services.query_router import classify_query_route
from services.semantic_memory import maybe_create_semantic_memory, search_semantic_memories
from services.storage import (
    upload_frame,
    store_frame_record,
    get_latest_frame,
    get_recent_frame_embeddings,
    get_object_counts,
)
from services.search import search_frames
from services.vision import (
    ask_claude_about_frames,
    ask_claude_about_memories,
    classify_question_mode,
    stream_claude_visual,
    stream_claude_memories,
)

import logging
logging.basicConfig(level=logging.INFO)

# Shared frame buffer for live feed
_latest_display_frame: bytes | None = None
_frame_version = 0
_frame_condition = asyncio.Condition()

# Voice channel — connected WebSocket clients
_voice_clients: set[WebSocket] = set()
_voice_lock = asyncio.Lock()
_semantic_memory_lock = asyncio.Lock()
_last_semantic_memory_attempt = 0.0
SEMANTIC_MEMORY_COOLDOWN_SECONDS = 20.0


_florence_semaphore: asyncio.Semaphore | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _florence_semaphore
    _florence_semaphore = asyncio.Semaphore(1)
    _metrics_service.init()

    warmed = 0
    try:
        warmed = warm_state(get_recent_frame_embeddings(limit=WINDOW_SIZE))
    except Exception as exc:
        logging.warning("Senova dedup warm-state failed: %s", exc)

    # Load Florence-2 in background thread so startup is non-blocking
    try:
        from services.florence2 import load_model as _load_florence  # noqa: PLC0415
        await asyncio.to_thread(_load_florence)
    except Exception as exc:
        logging.warning("Florence-2 load skipped: %s", exc)

    # Pre-warm the sentence-transformer text embedding model.
    # Without this, the first frame upload triggers model init inside the request
    # handler, causing a multi-second stall that makes the frontend time out and
    # get stuck on "Starting...".
    try:
        from services.text_embeddings import embed_text_semantic  # noqa: PLC0415
        await asyncio.to_thread(embed_text_semantic, "warmup")
        logging.info("Text embedding model warmed up.")
    except Exception as exc:
        logging.warning("Text embedding warmup skipped: %s", exc)

    print(f"Senova v3 backend ready — CLIP loaded, Florence loaded, text-embed warmed, dedup warm: {warmed} frame(s).")
    yield


# ── C2 / D2: pHash deduplication with time-based override ───────────────────
# DCT-based perceptual hash detects structural similarity rather than raw pixel
# values, so it correctly ignores JPEG compression noise while catching real
# content changes (better than the old 8×8 grayscale pixel diff).
#
# D2: _last_phash_accept_time tracks when the pHash filter last let a frame
# through. If PHASH_FORCE_INTERVAL_S seconds have elapsed, the similarity check
# is bypassed unconditionally so a fresh frame always reaches the CLIP window,
# no matter how static the scene looks at the perceptual-hash level.
import time as _time_module
PHASH_FORCE_INTERVAL_S = 20  # seconds

_last_phash = None            # imagehash.ImageHash | None
_last_phash_accept_time = 0.0 # epoch seconds of last pHash-accepted frame


def _compute_phash(image_bytes: bytes):
    """Compute a 64-bit pHash. Runs in thread (PIL + DCT)."""
    import imagehash
    from PIL import Image
    import io
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return imagehash.phash(img, hash_size=8)


def _phash_diff(h1, h2) -> float:
    """Normalised Hamming distance in [0, 1] over 64 bits."""
    return (h1 - h2) / 64.0


# ── Helpers ──────────────────────────────────────────────────────────────────

def _merge_memory_candidates(frame_results: list[dict], object_results: list[dict], limit: int = 5) -> list[dict]:
    merged = {}
    for frame in frame_results:
        key = frame.get("id") or frame.get("image_url")
        if not key:
            continue
        merged[key] = {**frame, "source": frame.get("source", "frame_search")}

    for obj in object_results:
        key = obj.get("frame_id") or obj.get("image_url") or obj.get("track_id")
        if not key:
            continue
        candidate = {
            "id": obj.get("frame_id") or obj.get("track_id"),
            "image_url": obj.get("image_url"),
            "timestamp": obj.get("timestamp"),
            "similarity": obj.get("similarity", 0),
            "source": obj.get("source", "object_track"),
            "object_label": obj.get("label"),
            "object_bbox": obj.get("bbox"),
            "track_id": obj.get("track_id"),
            "observation_count": obj.get("observation_count", 1),
        }
        if key in merged:
            merged[key].update({
                "similarity": max(merged[key].get("similarity", 0), candidate["similarity"]),
                "object_label": candidate.get("object_label") or merged[key].get("object_label"),
                "object_bbox": candidate.get("object_bbox") or merged[key].get("object_bbox"),
                "track_id": candidate.get("track_id") or merged[key].get("track_id"),
                "observation_count": candidate.get("observation_count", merged[key].get("observation_count", 1)),
                "source": "hybrid_match",
            })
        else:
            merged[key] = candidate

    ranked = sorted(merged.values(), key=lambda item: item.get("similarity", 0), reverse=True)
    return ranked[:limit]


def _weighted_rerank_candidates(
    *,
    question: str,
    query_route: str,
    frame_results: list[dict],
    object_results: list[dict],
    semantic_hits: list[dict],
    query_attrs: dict | None = None,
    limit: int = 5,
) -> list[dict]:
    if query_attrs is None:
        query_attrs = parse_query_attributes(question)

    query_tokens = {token.strip(" .,!?").lower() for token in question.split() if token.strip(" .,!?")}
    merged = _merge_memory_candidates(frame_results, object_results, limit=max(limit * 4, 12))

    semantic_labels = {
        str(label).lower()
        for memory in semantic_hits
        for label in (memory.get("object_labels") or [])
        if label
    }

    route_weights = {
        "object_location":   {"object": 0.28, "labels": 0.10, "attribute": 0.30, "confidence": 0.08, "semantic": 0.02, "diversity": 0.04},
        "object_identity":   {"object": 0.22, "labels": 0.08, "attribute": 0.35, "confidence": 0.05, "semantic": 0.05, "diversity": 0.04},
        "temporal":          {"object": 0.08, "labels": 0.04, "attribute": 0.12, "confidence": 0.03, "semantic": 0.20, "diversity": 0.03},
        "scene_description": {"object": 0.06, "labels": 0.04, "attribute": 0.10, "confidence": 0.02, "semantic": 0.05, "diversity": 0.08},
        "followup_visual":   {"object": 0.22, "labels": 0.10, "attribute": 0.28, "confidence": 0.06, "semantic": 0.06, "diversity": 0.04},
        "followup_memory":   {"object": 0.06, "labels": 0.04, "attribute": 0.10, "confidence": 0.02, "semantic": 0.20, "diversity": 0.03},
        "recap":             {"object": 0.05, "labels": 0.03, "attribute": 0.08, "confidence": 0.02, "semantic": 0.22, "diversity": 0.03},
        "general_chat":      {"object": 0.04, "labels": 0.02, "attribute": 0.06, "confidence": 0.01, "semantic": 0.02, "diversity": 0.03},
    }
    w = route_weights.get(
        query_route,
        {"object": 0.10, "labels": 0.06, "attribute": 0.18, "confidence": 0.03, "semantic": 0.04, "diversity": 0.03},
    )

    reranked = []
    seen_sources: dict[str, int] = {}

    for candidate in merged:
        label = str(candidate.get("object_label") or "").lower()
        label_match = bool(label and label in query_tokens)
        semantic_match = bool(label and label in semantic_labels)
        observation_count = min(1.0, float(candidate.get("observation_count", 1)) / 8.0)

        cand_meta = candidate.get("metadata") or {}
        track_attrs = {
            "label": label,
            "dominant_colors": candidate.get("dominant_colors") or cand_meta.get("dominant_colors") or [],
            "shape_descriptors": candidate.get("shape_descriptors") or cand_meta.get("shape_descriptors") or {},
            "context_labels": candidate.get("context_labels") or cand_meta.get("context_labels") or [],
            "attribute_text": candidate.get("attribute_text") or cand_meta.get("attribute_text") or "",
            "ocr_text": candidate.get("ocr_text") or cand_meta.get("ocr_text") or "",
            "open_vocab_labels": candidate.get("open_vocab_labels") or cand_meta.get("open_vocab_labels") or [],
        }
        attr_score = attribute_match_score(query_attrs, track_attrs)

        attr_text = track_attrs["attribute_text"]
        attr_text_sim = 0.0
        if attr_text and candidate.get("track_id"):
            attr_query = query_attrs.get("attribute_query") or question
            attr_text_sim = score_query_against_attribute_text(attr_query, attr_text)

        source = candidate.get("source", "frame_search")
        diversity_penalty = w["diversity"] * seen_sources.get(source, 0)

        score = (
            float(candidate.get("similarity", 0.0))
            + (w["object"] if candidate.get("track_id") else 0.0)
            + (w["labels"] if label_match else 0.0)
            + (w["semantic"] if semantic_match else 0.0)
            + w["confidence"] * observation_count
            + w["attribute"] * attr_score
            + 0.12 * max(0.0, attr_text_sim - 0.20)
            - diversity_penalty
        )
        reranked.append({**candidate, "rerank_score": round(score, 4), "attr_score": round(attr_score, 4), "attr_text_sim": round(attr_text_sim, 4), "query_route": query_route})
        seen_sources[source] = seen_sources.get(source, 0) + 1

    reranked.sort(key=lambda item: item.get("rerank_score", item.get("similarity", 0.0)), reverse=True)
    return reranked[:limit]


async def _maybe_refresh_semantic_memory_task(force: bool = False):
    global _last_semantic_memory_attempt
    loop = asyncio.get_running_loop()
    now = loop.time()
    if not force and now - _last_semantic_memory_attempt < SEMANTIC_MEMORY_COOLDOWN_SECONDS:
        return None
    _last_semantic_memory_attempt = now

    if _semantic_memory_lock.locked():
        return None

    async with _semantic_memory_lock:
        try:
            record = await maybe_create_semantic_memory()
            if record:
                logging.info("Semantic memory created for %s -> %s", record.get("started_at"), record.get("ended_at"))
            return record
        except Exception as exc:
            logging.error("Semantic memory generation failed: %s", exc)
            return None


app = FastAPI(title="Senova", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "senova"}


# ── A2: Background frame storage task ────────────────────────────────────────
# Storage (Supabase upload + DB insert) moved to a background task so
# /api/frames returns ~5ms after the dedup check rather than ~200-400ms.

async def _index_frame_objects_task(
    frame_id: str,
    image_url: str,
    timestamp: str,
    image_bytes: bytes,
    dedup_reason: str,
):
    """
    Run object detection + attribute extraction in background.
    Semaphore limits concurrent Florence-2 calls to 1 at a time.
    Drops frame if semaphore queue is too deep (queue guard).
    """
    global _florence_semaphore
    sem = _florence_semaphore
    if sem is None:
        return
    # Queue guard: if semaphore is already being waited on, skip this frame
    if sem.locked():
        _metrics_service.increment("frames_skipped_queue_full")
        logging.debug("Florence semaphore busy — skipping object index for %s", frame_id)
        return
    async with sem:
        try:
            await asyncio.to_thread(
                index_frame_objects,
                frame_id=frame_id,
                image_url=image_url,
                timestamp=timestamp,
                image_bytes=image_bytes,
                dedup_reason=dedup_reason,
            )
        except Exception as exc:
            logging.error("Object indexing task failed: %s", exc)


async def _store_and_index_frame(
    image_bytes: bytes,
    embedding: list[float],
    candidate_timestamp: str,
    dedup_reason: str = "novel",
):
    """Runs in background: upload → store → object-index → semantic refresh."""
    try:
        image_url, timestamp = await asyncio.to_thread(upload_frame, image_bytes)
        record = await asyncio.to_thread(store_frame_record, image_url, embedding, timestamp)
        remember_frame(embedding, timestamp)
        asyncio.create_task(
            _index_frame_objects_task(record["id"], image_url, timestamp, image_bytes, dedup_reason)
        )
        asyncio.create_task(_maybe_refresh_semantic_memory_task())
    except Exception as exc:
        logging.error("Background frame storage failed: %s", exc)


# ── Frame Ingestion ───────────────────────────────────────────────────────────

@app.post("/api/frames", status_code=201)
async def ingest_frame(file: UploadFile = File(...)):
    global _latest_display_frame, _frame_version, _last_phash

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file")

    # Update live feed immediately (no waiting)
    _latest_display_frame = image_bytes
    async with _frame_condition:
        _frame_version += 1
        _frame_condition.notify_all()

    # ── C2 / D2: pHash pre-filter with time-based override ──────────────────
    # Similarity check is skipped when PHASH_FORCE_INTERVAL_S have elapsed so
    # any scene change (new or removed object, slow drift, lighting shift)
    # always produces a stored frame within a bounded time window.
    global _last_phash, _last_phash_accept_time
    try:
        ph = await asyncio.to_thread(_compute_phash, image_bytes)
        now_ts = _time_module.monotonic()
        time_since_accept = now_ts - _last_phash_accept_time
        force_by_time = time_since_accept >= PHASH_FORCE_INTERVAL_S

        if _last_phash is not None and not force_by_time and _phash_diff(_last_phash, ph) < 0.05:
            return {"status": "skipped", "reason": "phash_identical"}

        _last_phash = ph
        _last_phash_accept_time = now_ts
    except Exception:
        pass  # Fall through to CLIP if PIL/imagehash fails

    # ── A1: CLIP embedding off-thread ───────────────────────────────────────
    embedding = await asyncio.to_thread(embed_image, image_bytes)

    # History-window dedup (cheap, in-memory cosine check)
    candidate_timestamp = datetime.now(timezone.utc).isoformat()
    should_store, similarity, reason = should_store_frame(embedding, candidate_timestamp)
    if not should_store:
        return {"status": "skipped", "reason": reason, "similarity": similarity}

    # ── A2: Storage runs in background — respond immediately ────────────────
    asyncio.create_task(
        _store_and_index_frame(image_bytes, embedding, candidate_timestamp, dedup_reason=reason)
    )

    return {"status": "queued"}


# ── Display-only frame (no CLIP, just update live feed) ──────────────────────

@app.post("/api/frames/display", status_code=204)
async def display_frame(file: UploadFile = File(...)):
    global _latest_display_frame, _frame_version
    image_bytes = await file.read()
    if not image_bytes:
        return
    _latest_display_frame = image_bytes
    async with _frame_condition:
        _frame_version += 1
        _frame_condition.notify_all()


@app.get("/api/frames/live")
def live_frame():
    if _latest_display_frame is None:
        raise HTTPException(status_code=404, detail="No frames yet")
    return Response(content=_latest_display_frame, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/frames/latest")
def latest_frame():
    frame = get_latest_frame()
    if not frame:
        raise HTTPException(status_code=404, detail="No frames captured yet")
    return frame


# ── Search ────────────────────────────────────────────────────────────────────

class SearchRequest(BaseModel):
    query: str
    match_count: int = 5


@app.post("/api/search")
def search(req: SearchRequest):
    return {"results": search_frames(req.query, match_count=req.match_count)}


@app.post("/api/object-search")
def object_search(req: SearchRequest):
    return {"results": search_objects(req.query, match_count=req.match_count)}


@app.post("/api/semantic-search")
def semantic_search(req: SearchRequest):
    return {"results": search_semantic_memories(req.query, match_count=req.match_count)}


@app.post("/api/semantic-memory/refresh")
async def refresh_semantic_memory():
    record = await _maybe_refresh_semantic_memory_task(force=True)
    return {"status": "created" if record else "skipped", "memory": record}


# ── B1: Streaming Ask (SSE) ───────────────────────────────────────────────────
# Protocol:
#   event: metadata   data: {mode, query_route, frames, object_hits, semantic_hits}
#   event: token      data: {text}          (one per Claude token)
#   event: done       data: {best_frame, best_memory, answer, all_frames, ...}
#   event: error      data: {message}

class ConversationAnchor(BaseModel):
    type: str | None = None
    label: str | None = None
    best_frame: dict | None = None
    best_memory: dict | None = None


class ConversationItem(BaseModel):
    id: str | None = None
    role: str
    text: str
    created_at: str | None = None
    labels: list[str] = Field(default_factory=list)
    mode: str | None = None
    best_frame: dict | None = None
    all_frames: list[dict] = Field(default_factory=list)
    best_memory: dict | None = None
    all_memories: list[dict] = Field(default_factory=list)
    object_hits: list[dict] = Field(default_factory=list)
    semantic_hits: list[dict] = Field(default_factory=list)
    anchor: ConversationAnchor | None = None


class AskRequest(BaseModel):
    question: str
    session_id: str | None = None
    recent_turns: list[ConversationItem] = Field(default_factory=list)
    conversation_items: list[ConversationItem] = Field(default_factory=list)
    active_anchor: ConversationAnchor | None = None


def _sse(event: str, data: dict) -> str:
    """Format one SSE frame."""
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@app.get("/api/metrics")
def get_metrics():
    """Return live operational metrics — Florence success rate, fallback rate, latency."""
    return _metrics_service.get_all()


@app.post("/api/ask")
async def ask(req: AskRequest):
    """
    Streaming SSE endpoint.
    - metadata event arrives after retrieval (~200-400ms)
    - token events stream Claude's answer in real-time
    - done event carries best_frame / best_memory for the thumbnail
    """
    # Signal that a user query just arrived — boosts Florence usage for 30 s
    mark_query_active()
    _metrics_service.increment("query_count")

    # Vocab injection removed — CAPTION_TO_PHRASE_GROUNDING no longer used.
    # Object identification now relies on OD + per-crop OCR + detailed captions.

    async def event_stream():
        try:
            conversation_context = rank_conversation_context(
                question=req.question,
                conversation_items=[item.model_dump() for item in req.conversation_items],
                recent_turns=[turn.model_dump() for turn in req.recent_turns],
                active_anchor=req.active_anchor.model_dump() if req.active_anchor else None,
            )

            # B3: local intent classifier — no Claude round-trip
            mode = await classify_question_mode(req.question)
            query_route = classify_query_route(req.question, conversation_context)
            query_attrs = parse_query_attributes(req.question)

            if mode == "CHAT" and conversation_context.get("referential"):
                if conversation_context.get("best_frame"):
                    mode = "VISUAL"
                elif conversation_context.get("best_memory"):
                    mode = "RECAP"

            # Parallel retrieval (unchanged from before)
            frame_task = asyncio.to_thread(search_frames, req.question, match_count=5)
            object_task = asyncio.to_thread(search_objects, req.question, match_count=6)
            semantic_task = asyncio.to_thread(search_semantic_memories, req.question, 5)
            frames, object_hits, semantic_hits = await asyncio.gather(frame_task, object_task, semantic_task)
            frames = merge_context_frame(frames, conversation_context, limit=5)
            semantic_hits = merge_context_memory(semantic_hits, conversation_context, limit=5)

            if mode == "RECAP" and not semantic_hits:
                await _maybe_refresh_semantic_memory_task(force=True)
                semantic_hits = await asyncio.to_thread(search_semantic_memories, req.question, 5)
                semantic_hits = merge_context_memory(semantic_hits, conversation_context, limit=5)

            candidates = _weighted_rerank_candidates(
                question=req.question,
                query_route=query_route,
                frame_results=frames,
                object_results=object_hits,
                semantic_hits=semantic_hits,
                query_attrs=query_attrs,
                limit=5,
            )
            if candidates:
                mode = "VISUAL"

            # ── Emit metadata immediately ──────────────────────────────────
            yield _sse("metadata", {
                "mode": mode,
                "query_route": query_route,
                "frames": candidates,
                "object_hits": object_hits,
                "semantic_hits": semantic_hits,
                "conversation_context": {
                    "is_followup": conversation_context.get("is_followup", False),
                    "referential": conversation_context.get("referential", False),
                    "summary": conversation_context.get("summary", ""),
                },
            })

            # ── Stream Claude tokens ───────────────────────────────────────
            done_data: dict = {}

            if mode == "RECAP":
                gen = stream_claude_memories(
                    req.question, semantic_hits,
                    conversation_context=conversation_context, query_route=query_route,
                )
            elif candidates:
                gen = stream_claude_visual(
                    req.question, candidates, mode="VISUAL",
                    conversation_context=conversation_context, query_route=query_route,
                    live_frame_bytes=_latest_display_frame,
                )
            elif semantic_hits:
                gen = stream_claude_memories(
                    req.question, semantic_hits,
                    conversation_context=conversation_context, query_route=query_route,
                )
            else:
                gen = stream_claude_visual(
                    req.question, [],
                    mode="VISUAL",
                    conversation_context=conversation_context, query_route=query_route,
                    live_frame_bytes=_latest_display_frame,
                )

            async for event_type, payload in gen:
                if event_type == "token":
                    yield _sse("token", {"text": payload})
                elif event_type == "done":
                    done_data = payload

            done_data["mode"] = mode
            done_data["query_route"] = query_route
            done_data["object_hits"] = object_hits
            done_data["semantic_hits"] = semantic_hits
            yield _sse("done", done_data)

        except Exception as exc:
            logging.error("SSE ask error: %s", exc, exc_info=True)
            yield _sse("error", {"message": "Something went wrong. Please try again."})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "X-Accel-Buffering": "no",   # disable nginx buffering
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


# ── TTS (streaming audio back as edge-tts generates it) ──────────────────────

class TTSRequest(BaseModel):
    text: str


@app.post("/api/tts")
async def tts(req: TTSRequest):
    import edge_tts
    communicate = edge_tts.Communicate(req.text, voice="en-US-AriaNeural", rate="+5%")

    async def generate():
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                yield chunk["data"]

    return StreamingResponse(
        generate(),
        media_type="audio/mpeg",
        headers={"Cache-Control": "no-store"},
    )


# ── Reset / Debug ─────────────────────────────────────────────────────────────

@app.delete("/api/reset")
def reset_all():
    from services.storage import get_client, BUCKET_NAME
    client = get_client()
    deleted_files = 0
    try:
        files = client.storage.from_(BUCKET_NAME).list("frames")
        if files and isinstance(files, list):
            paths = [f"frames/{f['name']}" for f in files if f.get("name")]
            if paths:
                client.storage.from_(BUCKET_NAME).remove(paths)
                deleted_files = len(paths)
    except Exception as exc:
        logging.warning("Storage cleanup error: %s", exc)

    client.table("object_observations").delete().gte("timestamp", "1970-01-01T00:00:00+00:00").execute()
    client.table("object_tracks").delete().gte("latest_timestamp", "1970-01-01T00:00:00+00:00").execute()
    client.table("semantic_memories").delete().gte("ended_at", "1970-01-01T00:00:00+00:00").execute()
    result = client.table("frames").delete().gte("timestamp", "1970-01-01T00:00:00+00:00").execute()
    deleted_records = len(result.data) if result.data else 0
    reset_state()
    _metrics_service.reset()
    global _last_phash, _last_phash_accept_time
    _last_phash = None
    _last_phash_accept_time = 0.0
    return {"status": "reset", "deleted_files": deleted_files, "deleted_records": deleted_records}


@app.get("/api/debug")
def debug():
    from services.storage import get_client
    client = get_client()
    result = client.table("frames").select("id, timestamp, image_url, embedding").order("timestamp", desc=True).execute()
    frames = result.data or []
    object_counts = get_object_counts()
    total = len(frames)
    with_embedding = sum(1 for f in frames if f.get("embedding") is not None)
    previews = []
    for f in frames[:3]:
        emb = f.get("embedding")
        if emb is not None:
            emb_preview = emb[:60] + "..." if isinstance(emb, str) else str(emb[:4]) + f"... ({len(emb)} dims)"
        else:
            emb_preview = None
        previews.append({"id": f["id"], "timestamp": f["timestamp"], "image_url": f["image_url"], "embedding_preview": emb_preview})
    return {
        "total_frames": total,
        "frames_with_embedding": with_embedding,
        "object_tracks": object_counts["tracks"],
        "object_observations": object_counts["observations"],
        "semantic_memories": object_counts.get("semantic_memories", 0),
        "recent_frames": previews,
    }


# ── Voice channel ─────────────────────────────────────────────────────────────

async def _broadcast_voice(msg: dict, exclude: WebSocket | None = None):
    async with _voice_lock:
        clients = list(_voice_clients)
    dead = []
    for ws in clients:
        if ws is exclude:
            continue
        try:
            await ws.send_json(msg)
        except Exception:
            dead.append(ws)
    if dead:
        async with _voice_lock:
            for ws in dead:
                _voice_clients.discard(ws)


async def _process_voice_question(question: str):
    await _broadcast_voice({"type": "thinking"})
    try:
        conversation_context = rank_conversation_context(
            question=question, conversation_items=[], recent_turns=[], active_anchor=None,
        )
        mode = await classify_question_mode(question)
        query_route = classify_query_route(question, conversation_context)
        query_attrs = parse_query_attributes(question)

        frame_task = asyncio.to_thread(search_frames, question, match_count=5)
        object_task = asyncio.to_thread(search_objects, question, match_count=6)
        semantic_task = asyncio.to_thread(search_semantic_memories, question, 5)
        frames, object_hits, semantic_hits = await asyncio.gather(frame_task, object_task, semantic_task)

        if mode == "RECAP" and not semantic_hits:
            await _maybe_refresh_semantic_memory_task(force=True)
            semantic_hits = await asyncio.to_thread(search_semantic_memories, question, 5)

        candidates = _weighted_rerank_candidates(
            question=question, query_route=query_route, frame_results=frames,
            object_results=object_hits, semantic_hits=semantic_hits,
            query_attrs=query_attrs, limit=5,
        )
        if mode == "RECAP":
            result = await ask_claude_about_memories(question, semantic_hits, conversation_context=conversation_context, query_route=query_route)
        elif candidates:
            result = await ask_claude_about_frames(question, candidates, mode="VISUAL", conversation_context=conversation_context, query_route=query_route)
        elif semantic_hits:
            result = await ask_claude_about_memories(question, semantic_hits, conversation_context=conversation_context, query_route=query_route)
            result.setdefault("best_frame", None)
            result.setdefault("all_frames", [])
        else:
            result = await ask_claude_about_frames(question, [], mode="VISUAL", conversation_context=conversation_context, query_route=query_route)

        await _broadcast_voice({
            "type": "answer",
            "answer": result["answer"],
            "best_frame": result.get("best_frame"),
            "all_frames": result.get("all_frames", []),
            "semantic_hits": semantic_hits,
            "mode": mode,
            "query_route": query_route,
        })
    except Exception as exc:
        logging.error("Voice question processing failed: %s", exc)
        await _broadcast_voice({"type": "answer", "answer": "I had trouble accessing my memory right now.", "best_frame": None, "all_frames": []})


@app.websocket("/ws/voice")
async def voice_channel(ws: WebSocket):
    await ws.accept()
    async with _voice_lock:
        _voice_clients.add(ws)
    try:
        while True:
            msg = await ws.receive_json()
            msg_type = msg.get("type")
            if msg_type == "interim":
                await _broadcast_voice({"type": "interim", "text": msg.get("text", "")}, exclude=ws)
            elif msg_type == "question":
                question = msg.get("text", "").strip()
                if question:
                    await _broadcast_voice({"type": "question", "text": question}, exclude=ws)
                    asyncio.create_task(_process_voice_question(question))
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        async with _voice_lock:
            _voice_clients.discard(ws)


@app.websocket("/ws/feed")
async def feed_source(ws: WebSocket):
    global _latest_display_frame, _frame_version
    await ws.accept()
    try:
        while True:
            data = await ws.receive_bytes()
            _latest_display_frame = data
            async with _frame_condition:
                _frame_version += 1
                _frame_condition.notify_all()
    except WebSocketDisconnect:
        pass


@app.websocket("/ws/view")
async def feed_viewer(ws: WebSocket):
    await ws.accept()
    last_sent = None
    try:
        while True:
            frame = _latest_display_frame
            if frame is not None and frame is not last_sent:
                await ws.send_bytes(frame)
                last_sent = frame
            await asyncio.sleep(0.016)
    except (WebSocketDisconnect, Exception):
        pass


CAPTURE_DIR = Path(__file__).resolve().parent.parent / "capture"


@app.get("/capture")
def serve_capture():
    return FileResponse(CAPTURE_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
