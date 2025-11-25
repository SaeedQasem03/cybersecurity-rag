import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer

# ============================================================
#  Load FAISS + Metadata + Embedding Model
# ============================================================

INDEX_PATH = "faiss_index.faiss"
VECTORS_PATH = "faiss_vectors.npy"
META_PATH = "metadata.json"

print("Loading FAISS index...")
index = faiss.read_index(INDEX_PATH)

print("Loading vectors...")
vectors = np.load(VECTORS_PATH)

print("Loading metadata...")
with open(META_PATH, "r") as f:
    metadata = json.load(f)

# embedding model
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

# ============================================================
#  Search Function
# ============================================================


def search(query: str, k: int = 5):
    """
    Embeds query → searches FAISS → returns top-k matches.
    """

    # 1. Embed the incoming user query
    query_vec = model.encode([query], normalize_embeddings=True)

    # 2. Perform FAISS search
    scores, indices = index.search(query_vec, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):

        q = metadata[idx]["question"]
        a = metadata[idx]["answer"]

        results.append(
            {"score": float(score), "matched_question": q, "matched_answer": a}
        )

    return results



