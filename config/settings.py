# config.py

import os
from dotenv import load_dotenv

# Load .env from current directory
load_dotenv()


def get_env(key: str, default=None):
    """Safely fetch environment variables."""
    value = os.getenv(key, default)
    if value is None:
        raise ValueError(f"Missing required environment variable: {key}")
    return value


CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

OUTPUT_CHUNKS_DIR = "data/chunks/"
GEMINI_API_KEY = get_env("GEMINI_API_KEY")
GENERATION_MODEL = "models/gemini-2.5-flash"
EMBEDDING_MODEL = "models/text-embedding-004"
INPUT_CSV = "data/cybersecurity-qa-v1.csv"
