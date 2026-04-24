import asyncio
import os
import logging
import base64
import httpx
import anthropic
from datetime import datetime, timezone
from typing import AsyncGenerator

logger = logging.getLogger(__name__)

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")

_anthropic_client: anthropic.AsyncAnthropic | None = None


def get_anthropic_client() -> anthropic.AsyncAnthropic:
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = anthropic.AsyncAnthropic(api_key=ANTHROPIC_API_KEY)
    return _anthropic_client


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


def _format_clip_time(timestamp_str: str) -> str:
    ts = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
    now = datetime.now(timezone.utc)
    delta = now - ts
    seconds = int(delta.total_seconds())

    if seconds < 60:
        relative = "just now"
    elif seconds < 3600:
        minutes = seconds // 60
        relative = f"about {minutes} minute{'s' if minutes != 1 else ''} ago"
    elif seconds < 86400:
        hours = seconds // 3600
        relative = f"about {hours} hour{'s' if hours != 1 else ''} ago"
    else:
        days = seconds // 86400
        relative = f"about {days} day{'s' if days != 1 else ''} ago"

    local_ts = ts.astimezone()
    clock = local_ts.strftime("%I:%M %p").lstrip("0") or local_ts.strftime("%I:%M %p")
    return f"{clock} ({relative})"


# ── B3: Local keyword-based intent classifier ──────────────────────────────
# Eliminates one full Claude round-trip per query (~200-500ms savings).
# Only falls back to Claude for genuinely ambiguous edge cases.

_RECAP_HINTS = (
    "what happened", "summarize", "summary", "recap",
    "what have you seen", "what did i do", "what was i doing",
    "how was my day", "earlier today", "today so far",
    "this morning", "this afternoon", "tonight", "over the last",
    "tell me what", "show me what", "review my",
)

_CHAT_HINTS = (
    "hello", "hi there", "hey there", "good morning", "good afternoon",
    "good evening", "good night", "how are you", "thank you", "thanks",
    "bye", "goodbye", "tell me a joke", "what time is it", "what day is",
    "what's the weather", "can you hear me", "are you there",
    "nice to meet", "who are you", "what are you",
)

# Words that strongly imply a visual/spatial/temporal query about the environment
_VISUAL_STRONG = (
    "where", "find", "found", "locate", "look for", "search for",
    "did i", "did i put", "did i leave", "did i see",
    "have i", "what is on", "what was on", "what's on",
    "what did i", "what do i have", "what was i",
    "when did", "when was", "last time", "last seen",
    "saw", "seen", "placed", "left", "put",
    "show", "table", "desk", "counter", "shelf", "room",
    "kitchen", "bedroom", "bathroom", "living", "office",
)


async def _classify_intent(question: str) -> str:
    """Returns RECAP, VISUAL, or CHAT. Local-first, Claude fallback only for ambiguous."""
    lowered = question.lower()

    # RECAP: timeline / summary questions
    if any(hint in lowered for hint in _RECAP_HINTS):
        return "RECAP"

    # Strong visual signals → always VISUAL
    if any(hint in lowered for hint in _VISUAL_STRONG):
        return "VISUAL"

    # Clear social exchange with no visual keyword → CHAT
    if any(hint in lowered for hint in _CHAT_HINTS):
        return "CHAT"

    # Default to VISUAL — Senova's primary purpose is answering visual memory questions.
    # main.py will override to VISUAL anyway when candidates are found, so this is safe.
    return "VISUAL"


async def classify_question_mode(question: str) -> str:
    return await _classify_intent(question)


def _conversation_context_text(conversation_context: dict | None) -> str:
    if not conversation_context:
        return ""
    summary = (conversation_context.get("summary") or "").strip()
    if not summary:
        return ""
    return f"\nConversation context:\n{summary}\n"


def _query_route_text(query_route: str | None) -> str:
    if not query_route:
        return ""
    route_instructions = {
        "object_location": "This is an object-location question. Prioritize where the item was and when it was last seen.",
        "object_identity": "This is an object-identity or description question. Prioritize describing the referenced item, its visible type, color, label clues, or uncertainty.",
        "recap": "This is a recap question. Summarize activities and object behavior across time, not just one moment.",
        "temporal": "This is a temporal memory question. Prioritize time ordering, before/after relations, and recent changes.",
        "scene_description": "This is a scene-description question. Prioritize the overall setting and notable objects.",
        "followup_visual": "This is a visual follow-up question. Resolve the prior referent first, then answer about that same target.",
        "followup_memory": "This is a memory follow-up question. Reuse the prior memory target and answer consistently with that context.",
        "general_chat": "This is a general chat question unless visual evidence clearly applies.",
    }
    instruction = route_instructions.get(query_route)
    return f"\nQuery route: {query_route}\n{instruction}\n" if instruction else ""


def _build_frame_hint(frame: dict) -> str:
    parts: list[str] = []
    colors = frame.get("dominant_colors") or (frame.get("metadata") or {}).get("dominant_colors") or []
    if colors:
        parts.append("colors: " + ", ".join(colors))
    attr_text = frame.get("attribute_text") or (frame.get("metadata") or {}).get("attribute_text") or ""
    if attr_text:
        parts.append("description: " + attr_text)
    ocr_text = frame.get("ocr_text") or (frame.get("metadata") or {}).get("ocr_text") or ""
    if ocr_text:
        parts.append("text visible: " + ocr_text)
    open_vocab = frame.get("open_vocab_labels") or (frame.get("metadata") or {}).get("open_vocab_labels") or []
    if open_vocab:
        parts.append("also known as: " + ", ".join(open_vocab[:3]))
    return " | ".join(parts)


# ── A3: Parallel frame image fetcher ───────────────────────────────────────
# Previous code: sequential for-loop awaiting one image at a time.
# New: asyncio.gather over all frames simultaneously — saves 200-800ms.

async def _fetch_frames_parallel(frames: list[dict]) -> list[tuple[dict, bytes | None]]:
    """Download all frame images in parallel. Returns (frame, bytes_or_None) pairs."""
    async def _fetch_one(http: httpx.AsyncClient, frame: dict) -> tuple[dict, bytes | None]:
        try:
            resp = await http.get(frame["image_url"])
            if resp.status_code == 200:
                return (frame, resp.content)
            logger.warning("Frame HTTP %s: %s", resp.status_code, frame.get("image_url", "?"))
            return (frame, None)
        except Exception as exc:
            logger.warning("Frame fetch error: %s", exc)
            return (frame, None)

    async with httpx.AsyncClient(timeout=10.0) as http:
        results = await asyncio.gather(*[_fetch_one(http, f) for f in frames])
    return list(results)


def _build_visual_content(frames: list[dict], fetched: list[tuple[dict, bytes | None]]) -> tuple[list[dict], list[dict]]:
    """
    Build the Claude content array from parallel-fetched frame images.
    Returns (content_blocks, loaded_frames).
    """
    content: list[dict] = []
    loaded_frames: list[dict] = []

    for idx, (frame, image_bytes) in enumerate(fetched):
        if image_bytes is None:
            continue
        image_b64 = base64.b64encode(image_bytes).decode("utf-8")
        content_type = _detect_media_type(image_bytes)
        ts = frame.get("timestamp") or ""
        clip_time = _format_clip_time(ts) if ts else "unknown time"
        object_hint = ""
        if frame.get("object_label"):
            object_hint = (
                f" | object candidate: {frame['object_label']}"
                f" | source: {frame.get('source', 'frame_search')}"
            )
        extra = _build_frame_hint(frame)
        if extra:
            object_hint += " | " + extra

        n = len(loaded_frames) + 1
        content.append({"type": "text", "text": f"[#{n} | {clip_time}{object_hint}]"})
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": content_type, "data": image_b64},
        })
        loaded_frames.append(frame)

    return content, loaded_frames


def _visual_system_prompt(question: str, conversation_context: dict | None, query_route: str | None, has_live: bool = False) -> str:
    live_instructions = ""
    if has_live:
        live_instructions = """
LIVE FRAME (first image — labelled [LIVE]):
- This is what the camera sees RIGHT NOW, at the moment the user asked.
- For any location or "where is" question, ALWAYS check the LIVE frame first.
- If the object is visible in the LIVE frame, answer based on that — it is the most current sighting.
- Only fall back to the numbered historical observations if the object is NOT visible in the LIVE frame.
- When answering from the LIVE frame, say "right now" or "currently" instead of a clock time.
"""

    return f"""You are Senova, an always-on memory assistant worn as glasses. You have been passively watching the user's environment.

The user is asking: "{question}"
{_conversation_context_text(conversation_context)}
{_query_route_text(query_route)}
{live_instructions}
Each historical observation is labelled [#N | <time>]. Use these labels ONLY to select your BEST_MATCH number — never mention them in your spoken response.

CRITICAL — Visual inspection rules:
- You receive actual photographs from the user's environment. The object labels and metadata are machine-generated hints — they can be WRONG or too generic (e.g. a product box labelled just "box"). DO NOT rely on labels alone.
- Inspect every image carefully. Read any visible text, logos, brand names, or product labels directly from the image — even if the machine metadata does not mention them.
- If the user asks for something by brand or product name (e.g. "BaByliss trimmer", "Dove shampoo"), scan the images for visible text that matches. A package, box, or bottle may contain the product name even if the label says only "box" or "bottle".
- When a match is found visually that the metadata missed, still answer confidently — trust what you see in the image over the text labels.

Rules for your response text:
- Speak in first person as a continuous memory: "I saw...", "I noticed...", "It was...", "Right now I can see...". NEVER say "clip", "image", "photo", "picture", "frame", "scene", "record", or any similar word.
- NEVER describe or reference multiple observations. Pick the single best one and describe only that.
- If the question is a follow-up using words like "that", "it", or "the one", use the conversation context to resolve the referent before answering.
- If this is an identity or description question, focus on visible properties and label clues of the best observation before location details.
- If this is a location question, focus on exact place and time before extra description.
- If you can identify what the user is asking about from a LIVE frame: say where it is right now. Max 2 sentences.
- If you can identify what the user is asking about from a historical frame: state (1) the exact clock time (e.g. "at 3:24 PM") and (2) precisely where it was. Max 2 sentences. Omitting the time is not allowed.
- If none of the observations show what they are asking about: say you have not seen it recently. Do NOT mention any time. Max 1 sentence.
- Only use plain ASCII characters (no special dashes or symbols).

End your response with exactly one of:
  BEST_MATCH: <N>
  BEST_MATCH: NONE"""


# ── B1: BEST_MATCH sentinel filter for streaming ────────────────────────────
# Buffers the last N chars to intercept "BEST_MATCH: ..." before it reaches
# the client, without holding back any normal answer text.

_SENTINEL = "BEST_MATCH:"
_SENTINEL_LEN = len(_SENTINEL)

_MEM_SENTINEL = "BEST_MEMORY:"
_MEM_SENTINEL_LEN = len(_MEM_SENTINEL)


def _make_sentinel_filter(sentinel: str):
    """Return a stateful filter function that strips the sentinel from a token stream."""
    buf = [""]          # rolling tail buffer
    captured = [""]     # text after sentinel
    triggered = [False]

    def feed(chunk: str) -> str:
        """Returns the clean text to emit (may be empty string to suppress)."""
        if triggered[0]:
            captured[0] += chunk
            return ""

        combined = buf[0] + chunk
        idx = combined.find(sentinel)
        if idx != -1:
            triggered[0] = True
            emit = combined[:idx]
            captured[0] = combined[idx:]
            buf[0] = ""
            return emit

        # Safe to emit everything except the last (sentinel_len - 1) chars
        safe_end = max(0, len(combined) - (len(sentinel) - 1))
        emit = combined[:safe_end]
        buf[0] = combined[safe_end:]
        return emit

    def flush() -> tuple[str, str]:
        """Returns (remaining_clean_text, sentinel_tail_for_parsing)."""
        if triggered[0]:
            return "", captured[0]
        return buf[0], ""

    return feed, flush


# ── B1: Streaming visual answer ─────────────────────────────────────────────

async def stream_claude_visual(
    question: str,
    frames: list[dict],
    mode: str | None = None,
    conversation_context: dict | None = None,
    query_route: str | None = None,
    live_frame_bytes: bytes | None = None,
) -> AsyncGenerator[tuple[str, str | dict], None]:
    """
    Async generator yielding (event_type, payload) tuples:
      ('token', str)      — answer text chunk
      ('done', dict)      — final metadata: answer, best_frame, all_frames

    live_frame_bytes: the raw JPEG of what the camera sees RIGHT NOW.
    When provided it is prepended as the first image so Claude always has
    access to the current moment — not just indexed history. This is the
    primary fix for "last seen" queries showing stale positions.
    """
    import base64 as _base64  # noqa: PLC0415

    # Build live-frame prefix if we have a current camera frame
    live_content: list[dict] = []
    has_live = False
    if live_frame_bytes:
        try:
            live_b64 = _base64.b64encode(live_frame_bytes).decode()
            live_content = [
                {"type": "text", "text": "[LIVE — what the camera sees right now]"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": live_b64}},
            ]
            has_live = True
        except Exception:
            pass

    if not frames and not has_live:
        yield ("done", {"answer": "I haven't seen that recently.", "best_frame": None, "all_frames": []})
        return

    # A3: fetch all frame images in parallel
    fetched = await _fetch_frames_parallel(frames)
    content, loaded_frames = _build_visual_content(frames, fetched)

    if not loaded_frames and not has_live:
        yield ("done", {"answer": "I haven't seen that recently.", "best_frame": None, "all_frames": []})
        return

    # Prepend live frame — Claude sees current state first
    content = live_content + content
    content.append({"type": "text", "text": _visual_system_prompt(question, conversation_context, query_route, has_live=has_live)})

    client = get_anthropic_client()
    full_answer = ""
    feed, flush = _make_sentinel_filter(_SENTINEL)

    async with client.messages.stream(
        model=ANTHROPIC_MODEL,
        max_tokens=200,
        messages=[{"role": "user", "content": content}],
    ) as stream:
        async for chunk in stream.text_stream:
            clean = feed(chunk)
            if clean:
                full_answer += clean
                yield ("token", clean)

    remaining, sentinel_tail = flush()
    if remaining:
        full_answer += remaining
        yield ("token", remaining)

    # Parse BEST_MATCH from tail
    best_match_idx = None
    combined_tail = sentinel_tail
    if _SENTINEL in combined_tail:
        token_part = combined_tail.split(_SENTINEL, 1)[1].strip().upper()
        if token_part and token_part != "NONE":
            try:
                idx = int(token_part.split()[0]) - 1
                best_match_idx = max(0, min(idx, len(loaded_frames) - 1))
            except (ValueError, IndexError):
                pass

    best_frame = None
    if best_match_idx is not None:
        best_frame = {
            "image_url": loaded_frames[best_match_idx].get("image_url"),
            "timestamp": loaded_frames[best_match_idx].get("timestamp", ""),
        }

    yield ("done", {
        "answer": full_answer.strip(),
        "best_frame": best_frame,
        "all_frames": [
            {"image_url": f.get("image_url"), "timestamp": f.get("timestamp", ""), "similarity": f.get("similarity", 0)}
            for f in frames
        ],
    })


# ── B1: Streaming memory answer ──────────────────────────────────────────────

async def stream_claude_memories(
    question: str,
    memories: list[dict],
    conversation_context: dict | None = None,
    query_route: str | None = None,
) -> AsyncGenerator[tuple[str, str | dict], None]:
    """
    Async generator yielding ('token', str) or ('done', dict).
    """
    if not memories:
        yield ("done", {
            "answer": "I do not have enough long-term memory yet to answer that.",
            "best_memory": None,
            "best_frame": None,
            "all_frames": [],
            "all_memories": [],
        })
        return

    content = []
    for idx, memory in enumerate(memories, start=1):
        labels = ", ".join(memory.get("object_labels") or []) or "none"
        meta = memory.get("metadata") or {}
        episode_summary = "; ".join(meta.get("object_episode_summary") or [])
        attr_summaries = "; ".join(meta.get("object_attribute_summaries") or [])
        memory_text = (
            f"[MEMORY #{idx}]\n"
            f"Window: {memory.get('started_at')} to {memory.get('ended_at')}\n"
            f"Frames: {memory.get('frame_count', 0)}\n"
            f"Objects: {labels}\n"
        )
        if attr_summaries:
            memory_text += f"Object details: {attr_summaries}\n"
        if episode_summary:
            memory_text += f"Activity: {episode_summary}\n"
        memory_text += f"Summary: {memory.get('summary_text', '')}"
        content.append({"type": "text", "text": memory_text})

    content.append({"type": "text", "text": (
        "You are Senova, a memory assistant for a user with dementia.\n\n"
        f'The user asked: "{question}"\n'
        f"{_conversation_context_text(conversation_context)}"
        f"{_query_route_text(query_route)}\n"
        "Answer using the memory entries above. For recap-style questions, synthesize the relevant entries "
        "into a concise natural answer in first person, using plain ASCII only. Prefer concrete activities, "
        "locations, routines, and notable objects. If this is a follow-up question, use the conversation "
        "context to resolve the referent before answering. If the memories are weak or unrelated, say that clearly.\n\n"
        "End with exactly one line in this format:\n"
        "BEST_MEMORY: <N>\n"
        "or\n"
        "BEST_MEMORY: NONE"
    )})

    client = get_anthropic_client()
    full_answer = ""
    feed, flush = _make_sentinel_filter(_MEM_SENTINEL)

    async with client.messages.stream(
        model=ANTHROPIC_MODEL,
        max_tokens=220,
        messages=[{"role": "user", "content": content}],
    ) as stream:
        async for chunk in stream.text_stream:
            clean = feed(chunk)
            if clean:
                full_answer += clean
                yield ("token", clean)

    remaining, sentinel_tail = flush()
    if remaining:
        full_answer += remaining
        yield ("token", remaining)

    best_memory_idx = None
    if _MEM_SENTINEL in sentinel_tail:
        token_part = sentinel_tail.split(_MEM_SENTINEL, 1)[1].strip().upper()
        if token_part and token_part != "NONE":
            try:
                idx = int(token_part.split()[0]) - 1
                best_memory_idx = max(0, min(idx, len(memories) - 1))
            except (ValueError, IndexError):
                pass

    yield ("done", {
        "answer": full_answer.strip(),
        "best_memory": memories[best_memory_idx] if best_memory_idx is not None else None,
        "best_frame": None,
        "all_frames": [],
        "all_memories": memories,
    })


# ── Non-streaming versions kept for the voice WebSocket path ─────────────────

async def ask_claude_about_frames(
    question: str,
    frames: list[dict],
    mode: str | None = None,
    conversation_context: dict | None = None,
    query_route: str | None = None,
) -> dict:
    if not frames:
        return {"answer": "I haven't seen that recently.", "best_frame": None, "all_frames": []}

    fetched = await _fetch_frames_parallel(frames)
    content, loaded_frames = _build_visual_content(frames, fetched)
    if not loaded_frames:
        return {"answer": "I haven't seen that recently.", "best_frame": None, "all_frames": []}

    content.append({"type": "text", "text": _visual_system_prompt(question, conversation_context, query_route)})

    client = get_anthropic_client()
    response = await client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=200,
        messages=[{"role": "user", "content": content}],
    )
    raw_answer = response.content[0].text

    best_match_idx = None
    answer_text = raw_answer
    if _SENTINEL in raw_answer:
        parts = raw_answer.rsplit(_SENTINEL, 1)
        answer_text = parts[0].strip()
        token = parts[1].strip().upper()
        if token != "NONE":
            try:
                idx = int(token.split()[0]) - 1
                best_match_idx = max(0, min(idx, len(loaded_frames) - 1))
            except (ValueError, IndexError):
                pass

    best_frame = None
    if best_match_idx is not None:
        best_frame = {
            "image_url": loaded_frames[best_match_idx].get("image_url"),
            "timestamp": loaded_frames[best_match_idx].get("timestamp", ""),
        }
    return {
        "answer": answer_text,
        "best_frame": best_frame,
        "all_frames": [
            {"image_url": f.get("image_url"), "timestamp": f.get("timestamp", ""), "similarity": f.get("similarity", 0)}
            for f in frames
        ],
    }


async def ask_claude_about_memories(
    question: str,
    memories: list[dict],
    conversation_context: dict | None = None,
    query_route: str | None = None,
) -> dict:
    if not memories:
        return {
            "answer": "I do not have enough long-term memory yet to answer that.",
            "best_memory": None, "best_frame": None, "all_frames": [], "all_memories": [],
        }

    content = []
    for idx, memory in enumerate(memories, start=1):
        labels = ", ".join(memory.get("object_labels") or []) or "none"
        meta = memory.get("metadata") or {}
        episode_summary = "; ".join(meta.get("object_episode_summary") or [])
        attr_summaries = "; ".join(meta.get("object_attribute_summaries") or [])
        memory_text = (
            f"[MEMORY #{idx}]\n"
            f"Window: {memory.get('started_at')} to {memory.get('ended_at')}\n"
            f"Frames: {memory.get('frame_count', 0)}\n"
            f"Objects: {labels}\n"
        )
        if attr_summaries:
            memory_text += f"Object details: {attr_summaries}\n"
        if episode_summary:
            memory_text += f"Activity: {episode_summary}\n"
        memory_text += f"Summary: {memory.get('summary_text', '')}"
        content.append({"type": "text", "text": memory_text})

    content.append({"type": "text", "text": (
        "You are Senova, a memory assistant for a user with dementia.\n\n"
        f'The user asked: "{question}"\n'
        f"{_conversation_context_text(conversation_context)}"
        f"{_query_route_text(query_route)}\n"
        "Answer using the memory entries above. Synthesize into a concise natural answer in first person, "
        "using plain ASCII only. If the memories are weak or unrelated, say that clearly.\n\n"
        "End with exactly one line:\nBEST_MEMORY: <N>\nor\nBEST_MEMORY: NONE"
    )})

    client = get_anthropic_client()
    response = await client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=220,
        messages=[{"role": "user", "content": content}],
    )
    raw_answer = response.content[0].text
    best_memory_idx = None
    answer_text = raw_answer
    if _MEM_SENTINEL in raw_answer:
        parts = raw_answer.rsplit(_MEM_SENTINEL, 1)
        answer_text = parts[0].strip()
        token = parts[1].strip().upper()
        if token != "NONE":
            try:
                best_memory_idx = max(0, min(int(token.split()[0]) - 1, len(memories) - 1))
            except (ValueError, IndexError):
                pass

    return {
        "answer": answer_text,
        "best_memory": memories[best_memory_idx] if best_memory_idx is not None else None,
        "best_frame": None, "all_frames": [], "all_memories": memories,
    }
