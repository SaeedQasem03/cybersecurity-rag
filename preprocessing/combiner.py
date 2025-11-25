def combine_qa(df):
    documents = []
    for i, row in df.iterrows():

        question = str(row["question"]).strip()
        answer = str(row["answer"]).strip()

        full_text = f"Question: {question}\nAnswer: {answer}"

        documents.append(
            {
                "doc_id": i,
                "question": question,
                "answer": answer,
                "full_text": full_text,
            }
        )

    return documents
