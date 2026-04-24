import re

from services.conversation_context import is_followup_question
from services.semantic_memory import is_recap_query

_COLOR_WORDS = frozenset({
    "red", "orange", "yellow", "green", "blue", "purple", "pink",
    "brown", "white", "black", "gray", "grey", "silver", "gold", "cyan",
    "beige", "cream", "dark", "light", "transparent", "clear",
})

_PACKAGING_WORDS = frozenset({
    "can", "canned", "tin", "bottle", "jar", "box", "bag", "pouch", "tube",
    "pill", "tablet", "capsule", "packet", "supplement", "vitamin", "remote",
    "charger", "cable", "glasses", "wallet", "keys",
})

_PRODUCT_TEXT_PATTERN = re.compile(r"\b[a-z0-9]{2,}\d[a-z0-9]*\b", re.IGNORECASE)


def _has_attribute_signals(lowered: str) -> bool:
    """Return True if the query contains color/packaging/product signals for attribute matching."""
    tokens = re.findall(r"\b[a-z]+\b", lowered)
    has_color = any(t in _COLOR_WORDS for t in tokens)
    has_packaging = any(t in _PACKAGING_WORDS for t in tokens)
    has_product_text = bool(_PRODUCT_TEXT_PATTERN.search(lowered))
    return has_color or has_packaging or has_product_text


def classify_query_route(question: str, conversation_context: dict | None = None) -> str:
    lowered = question.lower()

    if conversation_context and conversation_context.get("referential") and is_followup_question(question):
        if conversation_context.get("best_memory") and not conversation_context.get("best_frame"):
            return "followup_memory"
        return "followup_visual"

    if is_recap_query(question):
        return "recap"

    location_markers = (
        "where is",
        "where did i leave",
        "where was",
        "last seen",
        "still there",
        "still on",
        "where have i",
        "have you seen my",
    )
    identity_markers = (
        "what is",
        "what supplement",
        "what bottle",
        "who is",
        "what color",
        "read the label",
        "what brand",
        "what kind",
        "what type",
        "tell me about",
        "describe this",
        "identify",
    )
    temporal_markers = (
        "before that",
        "after that",
        "when did",
        "how long",
        "earlier",
        "today",
        "usually",
        "often",
        "routine",
        "last time",
        "do i normally",
    )
    scene_markers = (
        "what's in",
        "what is in",
        "describe",
        "what do you see",
        "what was on",
        "what can you see",
    )
    ocr_markers = (
        "read the label",
        "what does it say",
        "what is written",
        "read this",
        "spell out",
        "what text",
    )

    # OCR/label-reading questions
    if any(marker in lowered for marker in ocr_markers):
        return "object_identity"

    if any(marker in lowered for marker in location_markers):
        # Boost to object_identity if query has strong attribute signals (e.g. "red canned soda")
        if _has_attribute_signals(lowered):
            return "object_location"
        return "object_location"

    if any(marker in lowered for marker in identity_markers):
        return "object_identity"

    if any(marker in lowered for marker in temporal_markers):
        return "temporal"

    if any(marker in lowered for marker in scene_markers):
        return "scene_description"

    # Generic attribute-heavy queries without explicit location/identity markers
    if _has_attribute_signals(lowered):
        return "object_location"

    if is_followup_question(question):
        return "followup_visual"

    return "general_chat"
