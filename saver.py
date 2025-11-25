# saver.py

import os
from config import OUTPUT_CHUNKS_DIR


def save_chunks(chunks):
    os.makedirs(OUTPUT_CHUNKS_DIR, exist_ok=True)

    for i, chunk in enumerate(chunks):
        path = os.path.join(OUTPUT_CHUNKS_DIR, f"chunk_{i}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(chunk)

    print(f"[+] Saved {len(chunks)} chunks to {OUTPUT_CHUNKS_DIR}")
