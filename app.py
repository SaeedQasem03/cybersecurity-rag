import gradio as gr
import numpy as np

from vectorstore.faiss_store import FAISSVectorStore
from model.generator import generate_answer
from model.embedder import embed_text
from utils.logger import get_logger

logger = get_logger("app")

# -------------------------
# Load FAISS + metadata
# -------------------------
logger.info("Loading FAISS index + metadata...")
store = FAISSVectorStore.load("faiss_index.faiss", "metadata.json")
logger.info("FAISS loaded successfully!")


def build_context(results):
    """Return clean Q/A pairs without altering content."""
    context_blocks = []
    for item in results:
        context_blocks.append(f"Q: {item['question']}\nA: {item['answer']}")
    return "\n\n".join(context_blocks)


def search_and_answer(query):

    logger.info(f"🔎 New query received: {query}")

    # 1) Embed query
    logger.info("Embedding query...")
    query_vec = np.array(embed_text(query)).astype("float32")

    # 2) FAISS search
    logger.info("Searching FAISS index...")
    distances, indices = store.index.search(np.array([query_vec]), k=5)
    top_idx = indices[0].tolist()

    logger.info("Search complete. Retrieved indices: " + str(top_idx))

    # 3) Build context
    logger.info("Building context from retrieved metadata...")

    results = []
    for idx in top_idx:
        if idx < 0 or idx >= len(store.metadata):
            continue
        item = store.metadata[idx]
        logger.info(f"Retrieved row {idx}: Q='{item['question'][:60]}...'")
        results.append(item)

    if not results:
        return "No relevant results found.", ""

    # Compress context for better LLM reasoning
    context = build_context(results)

    # 4) Generate answer with Gemini
    logger.info("Passing context to Gemini for answer generation...")
    final_answer = generate_answer(query, context)

    logger.info("Answer generation complete.")
    return final_answer


ui = gr.Interface(
    fn=search_and_answer,
    inputs=gr.Textbox(label="Ask your cybersecurity question"),
    outputs=[
        gr.Markdown(label="Gemini Answer")
        #gr.Markdown(label="Context Used (compressed)"),
    ],
    title="Cybersecurity RAG Assistant",
    description="FAISS + bge + Gemini",
)

ui.launch(server_name="127.0.0.1", server_port=7860)
