

import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai

from embedding_service import generate_embedding

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY is missing. Check your backend .env file."
    )

gemini_client = genai.Client(api_key=api_key)

DB_PATH = BASE_DIR / "chroma_db"

chroma_client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = chroma_client.get_or_create_collection(
    name="ecommerce_collection"
)


def search_relevant_products(question, top_k=3):

    total_documents = collection.count()

    if total_documents == 0:
        return []

    query_embedding = generate_embedding(question)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_documents)
    )

    documents = results.get("documents", [])

    if not documents or not documents[0]:
        return []

    return documents[0]


def generate_answer(question, context):

    if not context or not context.strip():
        return (
            "I couldn't find this information in "
            "the available product documents."
        )

    prompt = f"""
You are an AI shopping assistant.

Answer using only the product information below.

Context:
{context}

User Question:
{question}

Do not invent product details.
If the answer is unavailable, say:
"I couldn't find this information in the available product documents."
"""

    response = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text or "No response generated."


def recommend_products(user_requirement, context=None):

    if not context:
        products = search_relevant_products(
            user_requirement,
            top_k=5
        )

        context = "\n\n".join(products)

    if not context or not context.strip():
        return (
            "No product information is available. "
            "Please upload product documents first."
        )

    prompt = f"""
You are an AI shopping assistant.

Recommend the most suitable products using only
the available product information.

User requirement:
{user_requirement}

Available product information:
{context}

For each recommended product, explain:
1. Product name
2. Price
3. Important features
4. Why it matches the requirement

Do not invent product details.
If information is insufficient, clearly mention it.
"""

    response = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text or "No recommendation generated."
