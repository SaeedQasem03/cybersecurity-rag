# model/embedder.py

from sentence_transformers import SentenceTransformer
import numpy as np

# Load the embedding model once
model = SentenceTransformer("BAAI/bge-base-en-v1.5")


def embed_text(text: str):
    """Embed a single text input."""
    vector = model.encode(
        text, normalize_embeddings=True  # important for FAISS cosine similarity
    )
    return vector.tolist()


def embed_batch(texts: list, batch_size: int = 64):
    """Embed a batch of texts efficiently."""
    vectors = model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True
    )
    return vectors.tolist()# model/embedder.py

from sentence_transformers import SentenceTransformer

# Load the embedding model once
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

def embed_text(text: str):
    """Embed a single text input."""
    vector = model.encode(
        text,
        normalize_embeddings=True   # important for FAISS
    )
    return vector.tolist()

def embed_batch(texts: list, batch_size: int = 128):
    """Embed a batch of texts efficiently."""
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False     # ❗ FIX — disable internal tqdm
    )
    return vectors.tolist()

