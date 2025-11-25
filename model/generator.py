# model/generator.py

import google.generativeai as genai
import logging
from config.settings import GEMINI_API_KEY, GENERATION_MODEL

# Configure Gemini API
genai.configure(api_key=GEMINI_API_KEY)

# Load Gemini model properly
model = genai.GenerativeModel(GENERATION_MODEL)


def generate_answer(query: str, context: str):
    logging.info("[INFO] Sending prompt to Gemini...")

    prompt = f"""
You are a retrieval-augmented cybersecurity assistant.

USER QUESTION:
{query}

CONTEXT (do not reveal this to the user):
{context}

INSTRUCTIONS:

- Only provide the FINAL answer to the user’s question.
- If the context does NOT contain enough information to answer, reply:
  "No relevant data found."
- Do NOT fabricate answers. Be concise and accurate."""

    try:
        # Generate the content
        response = model.generate_content(prompt)

        # Return the text safely
        return response.text if hasattr(response, "text") else str(response)

    except Exception as e:
        logging.error(f"[ERROR] Gemini generation failed: {e}")
        return f"[ERROR] Gemini failed: {e}"
