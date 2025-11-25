import faiss
import numpy as np
import json
import os


class FAISSVectorStore:
    def __init__(self, dim, index_path="faiss_index.faiss", meta_path="metadata.json"):
        self.dim = dim
        self.index_path = index_path
        self.meta_path = meta_path

        self.index = faiss.IndexFlatIP(dim)
        self.metadata = []

    def add(self, vectors, metadata_items):
        vectors = np.array(vectors).astype("float32")
        self.index.add(vectors)

        for m in metadata_items:
            self.metadata.append(m)

    def save(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)

        print(f"[✔] Saved FAISS index → {self.index_path}")
        print(f"[✔] Saved metadata → {self.meta_path}")

    @staticmethod
    def load(index_path="faiss_index.faiss", meta_path="metadata.json"):
        index = faiss.read_index(index_path)

        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        store = FAISSVectorStore(dim=index.d)
        store.index = index
        store.metadata = metadata
        return store
