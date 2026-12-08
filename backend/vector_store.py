
import uuid
from pathlib import Path
import chromadb

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "chroma_db"

client = chromadb.PersistentClient(path=str(DB_PATH))

collection = client.get_or_create_collection(
    name="ecommerce_collection"
)


def store_embeddings(chunks, embeddings):
    if not chunks:
        raise ValueError("No text chunks to store.")

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings count do not match.")

    ids = [str(uuid.uuid4()) for _ in chunks]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings
    )

    return len(ids)


def search_embeddings(query_embedding, top_k=3):
    if collection.count() == 0:
        return []

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count())
    )

    documents = results.get("documents")

    if not documents or not documents[0]:
        return []

    return documents[0]
