"""
Query attribute parser for arbitrary-object questions.
Extracts structured constraints (noun, colors, size, packaging, spatial, temporal)
from natural-language user queries so reranking can match them against stored track attributes.
"""
import re
import logging

logger = logging.getLogger(__name__)

_COLORS = frozenset({
    "red", "orange", "yellow", "green", "blue", "purple", "violet",
    "pink", "brown", "white", "black", "gray", "grey", "silver", "gold",
    "cyan", "beige", "cream", "dark", "light", "transparent", "clear",
    "maroon", "navy", "teal", "magenta", "lime", "indigo",
})

_SIZE_MAP: dict[str, str] = {
    "small": "small", "tiny": "small", "little": "small", "mini": "small", "miniature": "small",
    "medium": "medium", "mid": "medium", "midsize": "medium",
    "large": "large", "big": "large", "huge": "large", "giant": "large", "tall": "large",
}

_PACKAGING_MAP: dict[str, str] = {
    "can": "can", "canned": "can", "tin": "can",
    "bottle": "bottle", "bottled": "bottle",
    "box": "box", "boxed": "box", "carton": "box",
    "bag": "bag", "pouch": "bag",
    "tube": "tube",
    "jar": "jar",
    "cup": "cup", "mug": "mug",
    "packet": "packet", "pack": "packet",
    "pill": "pill", "tablet": "pill", "capsule": "pill",
    "remote": "remote", "controller": "remote",
    "charger": "charger", "cable": "cable", "cord": "cable",
    "glasses": "glasses", "sunglasses": "glasses",
    "wallet": "wallet", "purse": "bag",
    "keys": "keys", "keychain": "keys",
    "book": "book", "notebook": "book",
    "phone": "phone", "smartphone": "phone",
    "laptop": "laptop", "computer": "laptop",
    "device": "device",
    "supplement": "supplement", "vitamin": "supplement",
    "medication": "medication", "medicine": "medication",
    "shoe": "shoe", "shoes": "shoe", "sneaker": "shoe", "boot": "shoe",
    "hat": "hat", "cap": "hat",
    "watch": "watch",
    "headphone": "headphone", "earphone": "headphone", "earbuds": "headphone",
}

_SPATIAL_PHRASES = (
    "on the", "in the", "near the", "next to the", "beside the",
    "under the", "below the", "above the", "on top of",
    "behind the", "in front of", "by the", "at the",
    "inside the", "outside the", "around the", "along the",
    "on my", "in my", "near my", "next to my",
)

_TEMPORAL_WORDS = frozenset({
    "today", "yesterday", "earlier", "recently", "last", "morning", "afternoon",
    "evening", "night", "hour", "hours", "minutes", "now", "currently",
    "latest", "usual", "always", "normally", "typically", "before", "after",
    "ago", "previously", "lately", "just", "recently",
})

_STOPWORDS = frozenset({
    "i", "my", "a", "an", "the", "is", "are", "was", "where", "what", "which",
    "who", "do", "did", "see", "saw", "have", "has", "put", "left", "it", "that",
    "this", "those", "these", "of", "to", "for", "with", "in", "on", "at", "by",
    "about", "and", "or", "but", "if", "not", "no", "yes", "you", "we", "they",
    "he", "she", "me", "him", "her", "us", "them", "be", "been", "being",
    "get", "got", "go", "went", "come", "came", "know", "think", "find",
    "look", "looking", "can", "could", "should", "would", "will", "may", "might",
    "tell", "ask", "need", "want", "like", "help", "please", "thanks",
})


def parse_query_attributes(query: str) -> dict:
    """
    Parse a user query into structured attribute constraints.

    Returns a dict with keys:
    - noun: str | None — primary object noun (e.g. "soda", "bottle", "remote")
    - colors: list[str] — detected color words
    - size: str | None — "small" | "medium" | "large"
    - packaging: str | None — packaging/container type
    - spatial: list[str] — spatial phrase matches
    - temporal: list[str] — temporal hints
    - ocr_tokens: list[str] — tokens that look like product text
    - attribute_query: str — combined attribute search string for CLIP
    - raw: str — original query
    """
    lowered = query.lower()
    tokens = re.findall(r"\b[a-z0-9']+\b", lowered)

    colors = [t for t in tokens if t in _COLORS]

    size: str | None = None
    for t in tokens:
        if t in _SIZE_MAP:
            size = _SIZE_MAP[t]
            break

    packaging: str | None = None
    for t in tokens:
        if t in _PACKAGING_MAP:
            packaging = _PACKAGING_MAP[t]
            break

    spatial: list[str] = []
    for phrase in _SPATIAL_PHRASES:
        idx = lowered.find(phrase)
        if idx >= 0:
            rest = lowered[idx + len(phrase):].strip()
            words = rest.split()[:5]
            spatial.append((phrase + " " + " ".join(words)).strip())

    temporal = [t for t in tokens if t in _TEMPORAL_WORDS]

    # OCR-like product tokens: contain digits or look like brand names
    ocr_tokens = [t for t in tokens if any(c.isdigit() for c in t) and len(t) >= 2]

    noun_candidates = [
        t for t in tokens
        if t not in _STOPWORDS
        and t not in _COLORS
        and t not in _SIZE_MAP
        and t not in _PACKAGING_MAP
        and t not in _TEMPORAL_WORDS
        and len(t) > 2
    ]
    noun = noun_candidates[-1] if noun_candidates else None

    # Build a combined attribute query string for CLIP embedding
    parts: list[str] = []
    if colors:
        parts.extend(colors)
    if size:
        parts.append(size)
    if packaging:
        parts.append(packaging)
    if noun:
        parts.append(noun)
    attribute_query = " ".join(parts) if parts else query

    return {
        "noun": noun,
        "colors": colors,
        "size": size,
        "packaging": packaging,
        "spatial": spatial,
        "temporal": temporal,
        "ocr_tokens": ocr_tokens,
        "attribute_query": attribute_query,
        "raw": query,
    }


def attribute_match_score(query_attrs: dict, track_attrs: dict) -> float:
    """
    Score how well stored track attributes match parsed query attributes.
    Returns a float bonus in range [0.0, 1.0].
    """
    score = 0.0

    track_colors: list[str] = track_attrs.get("dominant_colors") or []
    query_colors: list[str] = query_attrs.get("colors") or []
    if query_colors and track_colors:
        color_hits = sum(1 for c in query_colors if c in track_colors)
        if color_hits > 0:
            score += 0.30 * min(1.0, color_hits / max(1, len(query_colors)))

    shape_info: dict = track_attrs.get("shape_descriptors") or {}
    q_size = query_attrs.get("size")
    if q_size and shape_info.get("size_category") == q_size:
        score += 0.12

    q_packaging = query_attrs.get("packaging")
    attr_text: str = (track_attrs.get("attribute_text") or "").lower()
    track_label: str = (track_attrs.get("label") or "").lower()
    context_labels: list[str] = track_attrs.get("context_labels") or []
    if q_packaging:
        if q_packaging in attr_text or q_packaging in track_label:
            score += 0.20

    q_noun = query_attrs.get("noun")
    if q_noun:
        if q_noun in track_label:
            score += 0.18
        elif q_noun in attr_text:
            score += 0.09

    q_spatial = query_attrs.get("spatial") or []
    if q_spatial and context_labels:
        ctx_text = " ".join(context_labels).lower()
        for sp in q_spatial:
            for word in sp.split():
                if len(word) > 3 and word in ctx_text:
                    score += 0.08
                    break

    q_ocr = query_attrs.get("ocr_tokens") or []
    ocr_text: str = (track_attrs.get("ocr_text") or "").lower()
    if q_ocr and ocr_text:
        for tok in q_ocr:
            if tok in ocr_text:
                score += 0.15
                break

    open_vocab: list[str] = track_attrs.get("open_vocab_labels") or []
    if open_vocab and q_noun:
        for label in open_vocab:
            if q_noun in label.lower():
                score += 0.14
                break

    return min(score, 1.0)
