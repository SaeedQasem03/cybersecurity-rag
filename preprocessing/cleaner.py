# cleaner.py

def clean_text(text):
    if text is None:
        return ""
    text = str(text)
    text = text.replace("\n", " ").replace("\t", " ")
    text = " ".join(text.split())
    return text

def clean_dataframe(df):
    df['question'] = df['question'].apply(clean_text)
    df['answer'] = df['answer'].apply(clean_text)
    return df
