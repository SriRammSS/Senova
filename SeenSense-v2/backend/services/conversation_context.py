from datetime import datetime, timezone

from services.clip import cosine_similarity, embed_text

REFERENTIAL_PHRASES = (
    "what is that",
    "what's that",
    "what supplement is that",
    "what color is it",
    "read that",
    "read the label",
    "is it still there",
    "is it still on",
    "tell me more about that",
    "what about that",
    "the one",
)
REFERENTIAL_TOKENS = {
    "that",
    "it",
    "there",
    "them",
    "those",
    "this",
    "one",
}


def _tokenize(text: str) -> set[str]:
    return {token.strip(" .,!?;:\"'()[]{}").lower() for token in text.split() if token.strip(" .,!?;:\"'()[]{}")}


def is_followup_question(question: str) -> bool:
    lowered = question.lower()
    if any(phrase in lowered for phrase in REFERENTIAL_PHRASES):
        return True
    tokens = _tokenize(lowered)
    return any(token in REFERENTIAL_TOKENS for token in tokens)


def _safe_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _conversation_item_text(item: dict) -> str:
    labels = " ".join(item.get("labels") or [])
    object_labels = " ".join(
        str(hit.get("label", ""))
        for hit in item.get("object_hits") or []
        if hit.get("label")
    )
    memory_labels = " ".join(
        str(label)
        for hit in item.get("semantic_hits") or []
        for label in hit.get("object_labels") or []
        if label
    )
    anchor = item.get("anchor") or {}
    anchor_label = anchor.get("label") or ""
    anchor_type = anchor.get("type") or ""
    mode = item.get("mode") or ""
    return " ".join(
        part for part in [item.get("text", ""), labels, object_labels, memory_labels, anchor_label, anchor_type, mode] if part
    ).strip()


def _recency_bonus(item: dict, index: int, total: int) -> float:
    created_at = _safe_timestamp(item.get("created_at"))
    if created_at is not None:
        age_minutes = (datetime.now(timezone.utc) - created_at.astimezone(timezone.utc)).total_seconds() / 60
        if age_minutes <= 2:
            return 0.18
        if age_minutes <= 10:
            return 0.12
        if age_minutes <= 30:
            return 0.08
        if age_minutes <= 120:
            return 0.04
    if total <= 1:
        return 0.08
    return 0.10 * ((index + 1) / total)


def _anchor_from_item(item: dict) -> dict | None:
    anchor = item.get("anchor") or {}
    best_frame = anchor.get("best_frame") or item.get("best_frame")
    best_memory = anchor.get("best_memory") or item.get("best_memory")
    if not best_frame and not best_memory:
        return None
    return {
        "type": anchor.get("type") or ("frame" if best_frame else "memory"),
        "label": anchor.get("label"),
        "best_frame": best_frame,
        "best_memory": best_memory,
        "source_text": item.get("text", ""),
    }


def rank_conversation_context(
    *,
    question: str,
    conversation_items: list[dict],
    recent_turns: list[dict],
    active_anchor: dict | None = None,
    limit: int = 3,
) -> dict:
    referential = is_followup_question(question)
    if not conversation_items and not active_anchor and not recent_turns:
        return {
            "is_followup": False,
            "referential": referential,
            "top_items": [],
            "recent_turns": [],
            "best_anchor": None,
            "best_frame": None,
            "best_memory": None,
            "summary": "",
        }

    query_tokens = _tokenize(question)
    query_embedding = embed_text(question)
    scored_items = []
    total = len(conversation_items)

    for index, item in enumerate(conversation_items):
        text_blob = _conversation_item_text(item)
        if not text_blob:
            continue
        item_tokens = _tokenize(text_blob)
        lexical_overlap = len(query_tokens & item_tokens) / max(1, len(query_tokens))
        similarity = cosine_similarity(query_embedding, embed_text(text_blob))
        labels = {str(label).lower() for label in item.get("labels") or []}
        label_bonus = 0.10 if any(token in labels for token in query_tokens) else 0.0
        anchor = _anchor_from_item(item)
        anchor_bonus = 0.16 if anchor else 0.0
        followup_bonus = 0.16 if referential and anchor else 0.0
        active_anchor_bonus = 0.0
        if active_anchor:
            active_label = str(active_anchor.get("label") or "").lower()
            if active_label and active_label in item_tokens:
                active_anchor_bonus = 0.14
            elif anchor and active_anchor.get("type") == anchor.get("type"):
                active_anchor_bonus = 0.08
        score = (
            float(similarity)
            + (0.30 * lexical_overlap)
            + label_bonus
            + anchor_bonus
            + followup_bonus
            + active_anchor_bonus
            + _recency_bonus(item, index, total)
        )
        if lexical_overlap > 0 or referential or anchor:
            scored_items.append(
                {
                    **item,
                    "score": round(score, 4),
                    "resolved_anchor": anchor,
                }
            )

    scored_items.sort(key=lambda item: item["score"], reverse=True)
    top_items = scored_items[:limit]

    best_anchor = None
    for item in top_items:
        if item.get("resolved_anchor"):
            best_anchor = item["resolved_anchor"]
            break
    if not best_anchor and active_anchor:
        best_anchor = active_anchor

    recent_slice = recent_turns[-4:]
    summary_lines = []
    if recent_slice:
        summary_lines.append("Recent turns:")
        for turn in recent_slice:
            role = turn.get("role", "user")
            text = (turn.get("text") or "").strip()
            if text:
                summary_lines.append(f"- {role}: {text}")
    if top_items:
        summary_lines.append("Relevant earlier turns:")
        for item in top_items:
            labels = ", ".join(item.get("labels") or [])
            label_text = f" | labels: {labels}" if labels else ""
            summary_lines.append(f"- assistant: {item.get('text', '')}{label_text}")
    if best_anchor:
        anchor_label = best_anchor.get("label") or "previously referenced target"
        summary_lines.append(f"Resolved prior anchor: {anchor_label} ({best_anchor.get('type', 'anchor')}).")

    return {
        "is_followup": bool(top_items or best_anchor or referential),
        "referential": referential,
        "top_items": top_items,
        "recent_turns": recent_slice,
        "best_anchor": best_anchor,
        "best_frame": (best_anchor or {}).get("best_frame"),
        "best_memory": (best_anchor or {}).get("best_memory"),
        "summary": "\n".join(summary_lines),
    }


def merge_context_frame(frame_results: list[dict], context: dict, limit: int = 5) -> list[dict]:
    best_frame = context.get("best_frame")
    if not best_frame:
        return frame_results[:limit]

    anchor_frame = {
        **best_frame,
        "similarity": max(float(best_frame.get("similarity", 0.0)), 1.05),
        "source": best_frame.get("source", "conversation_anchor"),
    }
    merged = [anchor_frame, *frame_results]
    deduped = []
    seen_urls = set()
    for frame in merged:
        image_url = frame.get("image_url")
        if image_url and image_url in seen_urls:
            continue
        if image_url:
            seen_urls.add(image_url)
        deduped.append(frame)
    return deduped[:limit]


def merge_context_memory(memory_results: list[dict], context: dict, limit: int = 5) -> list[dict]:
    best_memory = context.get("best_memory")
    if not best_memory:
        return memory_results[:limit]

    anchor_memory = {
        **best_memory,
        "similarity": max(float(best_memory.get("similarity", 0.0)), 1.05),
        "source": best_memory.get("source", "conversation_anchor"),
    }
    merged = [anchor_memory, *memory_results]
    deduped = []
    seen_ids = set()
    for memory in merged:
        memory_id = memory.get("id")
        if memory_id and memory_id in seen_ids:
            continue
        if memory_id:
            seen_ids.add(memory_id)
        deduped.append(memory)
    return deduped[:limit]
