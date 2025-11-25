from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(documents, chunk_size=400, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks = []

    for doc_id, doc in enumerate(documents):
        question = doc["question"]
        answer = doc["answer"]

        # Chunk separately
        q_chunks = splitter.split_text(question)
        a_chunks = splitter.split_text(answer)

        total_chunks = len(q_chunks) + len(a_chunks)

        # Add question chunks with correct flags
        for idx, chunk in enumerate(q_chunks):
            all_chunks.append(
                {
                    "text": chunk,
                    "doc_id": doc_id,
                    "question": question,
                    "answer": answer,
                    "chunk_index": idx,
                    "total_chunks": total_chunks,
                    "source_type": "question",
                    "is_question_chunk": True,
                    "is_answer_chunk": False,
                }
            )

        # Add answer chunks with correct flags
        for idx, chunk in enumerate(a_chunks):
            all_chunks.append(
                {
                    "text": chunk,
                    "doc_id": doc_id,
                    "question": question,
                    "answer": answer,
                    "chunk_index": len(q_chunks) + idx,
                    "total_chunks": total_chunks,
                    "source_type": "answer",
                    "is_question_chunk": False,
                    "is_answer_chunk": True,
                }
            )

    return all_chunks
