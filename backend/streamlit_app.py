
import streamlit as st
from PyPDF2 import PdfReader

from chunking import chunk_text
from embedding_service import generate_embedding
from vector_store import store_embeddings

from rag_service import (
    generate_answer,
    recommend_products,
    search_relevant_products
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="E-Commerce AI Assistant",
    page_icon="🛒",
    layout="wide"
)


# ==========================================
# SESSION STATE
# ==========================================

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

if "document_filename" not in st.session_state:
    st.session_state.document_filename = None

if "answer" not in st.session_state:
    st.session_state.answer = None

if "recommendation" not in st.session_state:
    st.session_state.recommendation = None


# ==========================================
# HEADER
# ==========================================

st.title("🛒 E-Commerce AI Assistant")

st.write(
    "AI-powered product search, questions and recommendations "
    "using RAG, Gemini and ChromaDB."
)

st.divider()


# ==========================================
# SIDEBAR - PDF UPLOAD
# ==========================================

st.sidebar.title("📄 Product Catalog")

st.sidebar.write(
    "Upload your product catalog PDF to build the AI knowledge base."
)

uploaded_file = st.sidebar.file_uploader(
    "Upload Product PDF",
    type=["pdf"]
)

if uploaded_file:

    st.sidebar.success(f"Selected: {uploaded_file.name}")

    if st.sidebar.button(
        "⚙️ Process Document",
        use_container_width=True
    ):

        try:
            with st.spinner("Processing product catalog..."):

                reader = PdfReader(uploaded_file)

                text = ""

                for page in reader.pages:
                    page_text = page.extract_text()

                    if page_text:
                        text += page_text + "\n"

                if not text.strip():
                    raise ValueError(
                        "No readable text found in this PDF."
                    )

                chunks = chunk_text(text)

                if not chunks:
                    raise ValueError(
                        "No text chunks were generated."
                    )

                embeddings = [
                    generate_embedding(chunk)
                    for chunk in chunks
                ]

                store_embeddings(chunks, embeddings)

                st.session_state.document_uploaded = True
                st.session_state.document_filename = uploaded_file.name

                st.session_state.answer = None
                st.session_state.recommendation = None

            st.sidebar.success(
                "✅ Document processed successfully!"
            )

        except Exception as e:
            st.sidebar.error(f"❌ Error: {str(e)}")


# ==========================================
# DOCUMENT STATUS
# ==========================================

if st.session_state.document_uploaded:

    st.sidebar.divider()

    st.sidebar.success("🟢 Knowledge Base Ready")

    st.sidebar.info(
        f"📄 {st.session_state.document_filename}"
    )


# ==========================================
# MAIN APPLICATION
# ==========================================

if not st.session_state.document_uploaded:

    st.info(
        "👈 Upload and process a PDF from the sidebar to start."
    )

    st.markdown("""
    ### What you can do

    💬 **Ask AI**  
    Ask questions about your uploaded documents.

    🛍️ **Get Recommendations**  
    Describe your requirements and get suitable recommendations.

    🔎 **RAG Search**  
    Get answers using information retrieved from your PDF.
    """)

else:

    col1, col2 = st.columns(2, gap="large")

    # ======================================
    # ASK AI
    # ======================================

    with col1:

        st.header("💬 Ask AI")

        st.caption(
            "Ask anything about the information in your PDF."
        )

        question = st.text_input(
            "Your question",
            placeholder="Which product is best for programming?",
            key="question_input"
        )

        if st.button(
            "🤖 Ask AI",
            use_container_width=True
        ):

            if question.strip():

                try:
                    with st.spinner(
                        "Searching and generating your answer..."
                    ):

                        # Retrieve relevant documents
                        results = search_relevant_products(
                            question,
                            top_k=3
                        )

                        # Results are already a list of strings
                        context = "\n\n".join(results)

                        # Generate answer using Gemini
                        answer = generate_answer(
                            question,
                            context
                        )

                        st.session_state.answer = answer

                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

            else:
                st.warning("Please enter a question.")

        if st.session_state.answer:

            st.divider()
            st.subheader("🤖 AI Answer")

            st.success(st.session_state.answer)

    # ======================================
    # PRODUCT RECOMMENDATIONS
    # ======================================

    with col2:

        st.header("🛍️ Product Recommendations")

        requirement = st.text_area(
            "What are you looking for?",
            placeholder="Laptop under ₹60,000 for programming"
        )

        if st.button(
            "✨ Recommend Products",
            use_container_width=True
        ):

            if requirement.strip():

                try:
                    with st.spinner(
                        "Finding the best recommendations..."
                    ):

                        # Retrieve relevant documents
                        results = search_relevant_products(
                            requirement,
                            top_k=5
                        )

                        # Convert list into context string
                        context = "\n\n".join(results)

                        # Generate recommendation using Gemini
                        recommendation = recommend_products(
                            requirement,
                            context
                        )

                        st.session_state.recommendation = recommendation

                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

            else:
                st.warning(
                    "Please enter your product requirement."
                )

        if st.session_state.recommendation:

            st.divider()
            st.subheader("✨ Recommendations")

            st.info(st.session_state.recommendation)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "E-Commerce AI Assistant • GenAI + RAG + ChromaDB + Streamlit"
)






