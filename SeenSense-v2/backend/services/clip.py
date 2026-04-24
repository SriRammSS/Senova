from functools import lru_cache
from sentence_transformers import SentenceTransformer
from PIL import Image
import io
import numpy as np

# Load once at import time — ~350MB, takes 10-30s first time
model = SentenceTransformer("clip-ViT-B-32")


def embed_image(image_bytes: bytes) -> list[float]:
    """Embed a raw JPEG into a 512-dim vector. Call via asyncio.to_thread."""
    image = Image.open(io.BytesIO(image_bytes))
    image = image.convert("RGB")
    embedding = model.encode(image)
    return embedding.tolist()


def embed_pil_image(image: Image.Image) -> list[float]:
    """Embed a PIL image into the same 512-dim vector space."""
    embedding = model.encode(image.convert("RGB"))
    return embedding.tolist()


# ── C3: LRU-cached text embedding ──────────────────────────────────────────
# Text queries repeat far more often than images (follow-ups, voice queries).
# Cache up to 512 recent queries to skip the CLIP encoder entirely on repeats.

@lru_cache(maxsize=512)
def _embed_text_cached(text: str) -> tuple:
    """Internal cached encoder — returns a hashable tuple."""
    return tuple(model.encode(text).tolist())


def embed_text(text: str) -> list[float]:
    """Embed a text query into the same 512-dim vector space (LRU-cached)."""
    return list(_embed_text_cached(text))


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    a_np, b_np = np.array(a), np.array(b)
    return float(np.dot(a_np, b_np) / (np.linalg.norm(a_np) * np.linalg.norm(b_np)))
