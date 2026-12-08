
import io

from fastapi import FastAPI, UploadFile, File, HTTPException
from PyPDF2 import PdfReader

from chunking import chunk_text
from embedding_service import generate_embedding
from vector_store import store_embeddings

from rag_service import (
    search_relevant_products,
    generate_answer,
    recommend_products
)

app = FastAPI(
    title="E-Commerce AI Assistant",
    description="AI-powered product search and recommendation API",
    version="1.0.0"
)


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "E-Commerce AI Assistant API is running"
    }


# Upload and process PDF documents
@app.post("/process-document")
async def process_document(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file."
        )

    contents = await file.read()

    try:
        reader = PdfReader(io.BytesIO(contents))

        text = ""

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read PDF: {str(e)}"
        )

    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="No readable text found in the PDF."
        )

    chunks = chunk_text(text)

    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="No text chunks were generated."
        )

    embeddings = []

    for chunk in chunks:
        embedding = generate_embedding(chunk)
        embeddings.append(embedding)

    store_embeddings(chunks, embeddings)

    return {
        "message": "Document processed successfully",
        "file": file.filename,
        "chunks_count": len(chunks)
    }


# Search products
@app.post("/search")
def search_products(question: str):

    relevant_products = search_relevant_products(
        question,
        top_k=3
    )

    return {
        "question": question,
        "results": relevant_products
    }


# Ask AI assistant
@app.post("/ask")
def ask_question(question: str):

    relevant_products = search_relevant_products(
        question,
        top_k=3
    )

    context = "\n\n".join(relevant_products)

    answer = generate_answer(
        question,
        context
    )

    return {
        "question": question,
        "answer": answer,
        "sources": relevant_products
    }



import traceback

@app.post("/recommend")
def recommend(user_requirement: str):

    try:
        result = recommend_products(user_requirement)

        return {
            "user_requirement": user_requirement,
            "recommendations": result
        }

    except Exception as e:
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
