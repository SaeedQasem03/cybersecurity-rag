# scripts/build_vectorstore.py

"""
Build FAISS Vector Store for Q&A Dataset
----------------------------------------
This script:
1) Loads the CSV
2) Cleans the dataset
3) Extracts questions + answers
4) Embeds ONLY the questions using bge-small-en-v1.5
5) Saves FAISS index + metadata

Run with:
python scripts/build_vectorstore.py
"""

from preprocessing.loader import load_csv
from preprocessing.cleaner import clean_dataframe

from model.embedder import embed_batch
from vectorstore.faiss_store import FAISSVectorStore

from tqdm import tqdm


print("\n====================")
print("STEP 1: Load CSV")
print("====================")
df = load_csv()

print("\n====================")
print("STEP 2: Clean Data")
print("====================")
df = clean_dataframe(df)

print("\n====================")
print("STEP 3: Extract Questions & Answers")
print("====================")
df["question"] = df["question"].astype(str)
df["answer"] = df["answer"].astype(str)

questions = df["question"].tolist()
answers = df["answer"].tolist()

total = len(questions)
print(f"Total Q&A pairs: {total}")

print("\n====================")
print("STEP 4: Embedding Questions (bge-small-en-v1.5)")
print("====================")

embeddings = []
metadata_list = []

BATCH_SIZE = 128

for batch_start in tqdm(range(0, total, BATCH_SIZE), desc="Embedding batches"):
    batch_questions = questions[batch_start : batch_start + BATCH_SIZE]

    # compute embeddings for batch
    batch_vectors = embed_batch(batch_questions, batch_size=BATCH_SIZE)
    embeddings.extend(batch_vectors)

    # store metadata (question + answer)
    for j, q in enumerate(batch_questions):
        metadata_list.append(
            {
                "id": batch_start + j,
                "question": q,
                "answer": answers[batch_start + j],
            }
        )

print("\n✔ Embedding complete!")
print(f"Total vectors: {len(embeddings)}")

print("\n====================")
print("STEP 5: Creating FAISS Vector Store")
print("====================")

emb_dim = len(embeddings[0])
store = FAISSVectorStore(dim=emb_dim)

print("Adding vectors to FAISS...")
store.add(embeddings, metadata_list)

print("\nSaving FAISS index + metadata...")
store.save()

print("\n===================================")
print("✔ DONE — Vector Store Built Successfully!")
print("===================================")
