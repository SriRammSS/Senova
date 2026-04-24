"""
Open-vocabulary object labeling using CLIP.
Scores stored object crops against candidate label descriptions so arbitrary-object
queries can match tracks that YOLO labeled too generically (e.g. "bottle" vs "red canned soda").

This avoids the complexity and latency of loading OWL-ViT by leveraging the CLIP model
that is already warmed up for frame search.
"""
import logging
import os
from PIL import Image

logger = logging.getLogger(__name__)

OPEN_VOCAB_THRESHOLD = float(os.getenv("OPEN_VOCAB_THRESHOLD", "0.22"))
OPEN_VOCAB_MAX_LABELS = int(os.getenv("OPEN_VOCAB_MAX_LABELS", "3"))

# Per-YOLO-label candidate open-vocabulary descriptions.
# These expand a generic YOLO class into the specific object types most likely
# to be confused with each other, enabling CLIP to select the best match.
_CANDIDATES_BY_LABEL: dict[str, list[str]] = {
    "bottle": [
        "water bottle", "soda bottle", "juice bottle", "plastic bottle",
        "glass bottle", "pill bottle", "vitamin bottle", "supplement bottle",
        "shampoo bottle", "lotion bottle", "sauce bottle", "oil bottle",
        "cleaning spray bottle", "wine bottle", "beer bottle",
    ],
    "cup": [
        "coffee cup", "tea cup", "coffee mug", "glass", "plastic cup",
        "paper cup", "juice glass", "water glass", "measuring cup",
        "travel mug", "thermos",
    ],
    "can": [
        "soda can", "cola can", "beer can", "energy drink can",
        "aluminum can", "canned food", "spray can", "paint can",
    ],
    "bowl": [
        "cereal bowl", "soup bowl", "salad bowl", "mixing bowl",
        "fruit bowl", "candy bowl",
    ],
    "book": [
        "hardcover book", "paperback book", "notebook", "journal",
        "magazine", "textbook", "recipe book", "diary",
    ],
    "remote": [
        "TV remote", "television remote control", "air conditioner remote",
        "universal remote", "gaming controller", "media remote",
    ],
    "cell phone": [
        "smartphone", "iPhone", "Android phone", "mobile phone", "flip phone",
    ],
    "laptop": [
        "laptop computer", "MacBook", "notebook computer", "gaming laptop",
    ],
    "keyboard": [
        "computer keyboard", "laptop keyboard", "bluetooth keyboard",
        "mechanical keyboard", "gaming keyboard",
    ],
    "mouse": [
        "computer mouse", "wireless mouse", "gaming mouse", "trackpad",
    ],
    "backpack": [
        "backpack", "school bag", "travel bag", "daypack", "hiking backpack",
    ],
    "handbag": [
        "purse", "handbag", "tote bag", "shoulder bag", "clutch",
    ],
    "suitcase": ["suitcase", "luggage", "travel case", "carry-on bag"],
    "umbrella": ["umbrella", "rain umbrella", "compact umbrella", "parasol"],
    "vase": ["flower vase", "decorative vase", "plant pot", "pottery"],
    "potted plant": [
        "indoor plant", "potted plant", "houseplant", "succulent",
        "cactus", "flower pot",
    ],
    "clock": [
        "wall clock", "alarm clock", "digital clock", "desk clock",
        "analog clock",
    ],
    "scissors": ["scissors", "office scissors", "kitchen scissors", "shears"],
    "knife": ["kitchen knife", "butter knife", "pocket knife", "chef knife"],
    "fork": ["fork", "salad fork", "dinner fork"],
    "spoon": ["spoon", "tablespoon", "teaspoon", "ladle"],
    "toothbrush": ["toothbrush", "electric toothbrush", "manual toothbrush"],
}

_GENERIC_CANDIDATES = [
    "household object", "personal item", "electronic device",
    "food item", "drink container", "clothing item", "tool", "medicine",
    "kitchen item", "office supply",
]


def _build_candidates(base_label: str) -> list[str]:
    return _CANDIDATES_BY_LABEL.get(base_label.lower(), _GENERIC_CANDIDATES[:])


def generate_open_vocab_labels(crop: Image.Image, base_label: str) -> list[str]:
    """
    Use CLIP image-text similarity to score candidate labels against the crop.
    Returns a list of the top matching open-vocabulary label strings.
    """
    try:
        from services.clip import embed_pil_image, embed_text, cosine_similarity
        candidates = _build_candidates(base_label)
        if not candidates:
            return []

        crop_embedding = embed_pil_image(crop)
        scored: list[tuple[str, float]] = []
        for label in candidates:
            text_emb = embed_text(label)
            score = cosine_similarity(crop_embedding, text_emb)
            if score >= OPEN_VOCAB_THRESHOLD:
                scored.append((label, round(float(score), 4)))

        scored.sort(key=lambda x: x[1], reverse=True)
        top = [label for label, _ in scored[:OPEN_VOCAB_MAX_LABELS]]
        if top:
            logger.debug("Open-vocab labels for %r: %s", base_label, top)
        return top
    except Exception as exc:
        logger.warning("Open-vocab label generation failed: %s", exc)
        return []


def score_query_against_attribute_text(query: str, attribute_text: str) -> float:
    """
    Use CLIP to score how well the query text matches the stored attribute text.
    Both are encoded as text; the similarity captures semantic overlap beyond exact token matching.
    """
    try:
        from services.clip import embed_text, cosine_similarity
        q_emb = embed_text(query)
        a_emb = embed_text(attribute_text)
        return float(cosine_similarity(q_emb, a_emb))
    except Exception as exc:
        logger.debug("Attribute text scoring failed: %s", exc)
        return 0.0
