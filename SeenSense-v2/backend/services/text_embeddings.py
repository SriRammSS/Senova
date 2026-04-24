from sentence_transformers import SentenceTransformer

_text_model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_text_semantic(text: str) -> list[float]:
    embedding = _text_model.encode(text)
    return embedding.tolist()
