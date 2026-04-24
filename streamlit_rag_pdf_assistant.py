"""DocSage AI — Basic end-to-end PDF RAG app

Run:
    pip install streamlit google-genai pypdf faiss-cpu numpy
    export GEMINI_API_KEY="your_api_key"
    streamlit run streamlit_rag_pdf_assistant.py

What it does:
    1) Upload a PDF
    2) Extract and chunk text
    3) Create Gemini embeddings
    4) Build a FAISS vector index
    5) Retrieve relevant chunks for each question
    6) Use Gemini to generate a grounded answer

This version is intentionally simple, resume-ready, and fully end-to-end.
"""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass
from typing import List, Tuple

import faiss
import numpy as np
import streamlit as st
from google import genai
from pypdf import PdfReader


# -----------------------------
# Configuration
# -----------------------------
APP_TITLE = "DocSage AI"
APP_SUBTITLE = "PDF Q&A using Gemini + Vector Search"
DEFAULT_EMBED_MODEL = "gemini-embedding-001"
DEFAULT_GEN_MODEL = "gemini-2.5-flash"
DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 4


# -----------------------------
# Data containers
# -----------------------------
@dataclass
class Chunk:
    chunk_id: int
    text: str
    page_numbers: List[int]


# -----------------------------
# Helpers
# -----------------------------
def get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to your environment before running the app."
        )
    return genai.Client(api_key=api_key)


@st.cache_resource(show_spinner=False)
def cached_client() -> genai.Client:
    return get_client()


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_pdf_text(uploaded_file) -> List[Tuple[int, str]]:
    """Return a list of (page_number, page_text)."""
    reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
    pages: List[Tuple[int, str]] = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = clean_text(text)
        if text:
            pages.append((i, text))
    return pages


def chunk_text_with_pages(
    pages: List[Tuple[int, str]], chunk_size: int, overlap: int
) -> List[Chunk]:
    """Chunk page text while keeping page numbers for citations."""
    chunks: List[Chunk] = []
    buffer_text = ""
    buffer_pages: List[int] = []
    chunk_id = 0

    def flush_buffer(text: str, pages_in_buffer: List[int]) -> None:
        nonlocal chunk_id
        text = text.strip()
        if text:
            chunks.append(Chunk(chunk_id=chunk_id, text=text, page_numbers=sorted(set(pages_in_buffer))))
            chunk_id += 1

    for page_num, page_text in pages:
        sentences = re.split(r"(?<=[.!?])\s+", page_text)
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(buffer_text) + len(sentence) + 1 <= chunk_size:
                buffer_text = (buffer_text + " " + sentence).strip()
                buffer_pages.append(page_num)
            else:
                flush_buffer(buffer_text, buffer_pages)
                if overlap > 0 and buffer_text:
                    overlap_text = buffer_text[-overlap:]
                    buffer_text = (overlap_text + " " + sentence).strip()
                else:
                    buffer_text = sentence
                buffer_pages = [page_num]

    flush_buffer(buffer_text, buffer_pages)
    return chunks


def embed_text(client: genai.Client, text: str, model: str) -> List[float]:
    response = client.models.embed_content(model=model, contents=text)
    # The SDK returns a list of embeddings for a single string as well.
    embedding = response.embeddings[0].values
    return list(embedding)


def normalize_vector(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


def build_faiss_index(
    client: genai.Client,
    chunks: List[Chunk],
    embed_model: str,
) -> Tuple[faiss.IndexFlatIP, np.ndarray]:
    vectors = []
    for chunk in chunks:
        vec = np.array(embed_text(client, chunk.text, embed_model), dtype=np.float32)
        vectors.append(normalize_vector(vec))

    if not vectors:
        raise ValueError("No chunks were created from the uploaded PDF.")

    matrix = np.vstack(vectors).astype(np.float32)
    dim = matrix.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(matrix)
    return index, matrix


def retrieve_top_k(
    client: genai.Client,
    index: faiss.IndexFlatIP,
    chunks: List[Chunk],
    query: str,
    embed_model: str,
    top_k: int,
) -> List[Tuple[Chunk, float]]:
    q_vec = np.array(embed_text(client, query, embed_model), dtype=np.float32)
    q_vec = normalize_vector(q_vec).reshape(1, -1)
    scores, indices = index.search(q_vec, top_k)

    results: List[Tuple[Chunk, float]] = []
    for idx, score in zip(indices[0], scores[0]):
        if idx == -1:
            continue
        results.append((chunks[int(idx)], float(score)))
    return results


def build_context(retrieved: List[Tuple[Chunk, float]]) -> str:
    lines = []
    for chunk, score in retrieved:
        pages = ", ".join(str(p) for p in chunk.page_numbers)
        lines.append(f"[Chunk {chunk.chunk_id} | Pages: {pages} | Similarity: {score:.3f}] {chunk.text}")
    return "\n\n".join(lines)


def answer_with_gemini(
    client: genai.Client,
    question: str,
    context: str,
    gen_model: str,
) -> str:
    prompt = f"""You are a precise document assistant.

Use only the context below to answer the question.
If the context is not enough, say you cannot find it in the document.
Keep the answer concise, factual, and easy to read.
Mention chunk numbers when relevant.

CONTEXT:
{context}

QUESTION:
{question}
"""
    response = client.models.generate_content(model=gen_model, contents=prompt)
    return response.text or "No response generated."


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title=APP_TITLE, page_icon="📄", layout="wide")
st.title(APP_TITLE)
st.caption(APP_SUBTITLE)

with st.sidebar:
    st.header("Settings")
    embed_model = st.text_input("Embedding model", value=DEFAULT_EMBED_MODEL)
    gen_model = st.text_input("Gemini model", value=DEFAULT_GEN_MODEL)
    chunk_size = st.slider("Chunk size", 300, 1800, DEFAULT_CHUNK_SIZE, 50)
    chunk_overlap = st.slider("Chunk overlap", 0, 400, DEFAULT_CHUNK_OVERLAP, 10)
    top_k = st.slider("Top-K retrieval", 2, 8, DEFAULT_TOP_K, 1)
    st.divider()
    st.write("**API key**")
    st.write("Set `GEMINI_API_KEY` in your environment before running the app.")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
question = st.text_input("Ask a question about the PDF", placeholder="What are the main findings?")

col1, col2 = st.columns([1, 1])
process_clicked = col1.button("Build index", type="primary", use_container_width=True)
answer_clicked = col2.button("Ask Gemini", use_container_width=True)

if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "index" not in st.session_state:
    st.session_state.index = None
if "index_ready" not in st.session_state:
    st.session_state.index_ready = False
if "page_count" not in st.session_state:
    st.session_state.page_count = 0

if process_clicked:
    if uploaded_file is None:
        st.error("Please upload a PDF first.")
    else:
        try:
            client = cached_client()
            with st.spinner("Reading PDF and preparing chunks..."):
                pages = extract_pdf_text(uploaded_file)
                if not pages:
                    st.error("No extractable text found in the PDF.")
                    st.stop()
                chunks = chunk_text_with_pages(pages, chunk_size, chunk_overlap)
                if not chunks:
                    st.error("The PDF could not be split into usable chunks.")
                    st.stop()
                index, _ = build_faiss_index(client, chunks, embed_model)

            st.session_state.chunks = chunks
            st.session_state.index = index
            st.session_state.index_ready = True
            st.session_state.page_count = len(pages)
            st.success(f"Indexed {len(chunks)} chunks from {len(pages)} pages.")
        except Exception as exc:
            st.exception(exc)

if answer_clicked:
    if not st.session_state.index_ready:
        st.error("Build the index first.")
    elif not question.strip():
        st.error("Type a question first.")
    else:
        try:
            client = cached_client()
            retrieved = retrieve_top_k(
                client=client,
                index=st.session_state.index,
                chunks=st.session_state.chunks,
                query=question.strip(),
                embed_model=embed_model,
                top_k=top_k,
            )
            context = build_context(retrieved)
            answer = answer_with_gemini(client, question.strip(), context, gen_model)

            left, right = st.columns([1.2, 1])
            with left:
                st.subheader("Answer")
                st.write(answer)
            with right:
                st.subheader("Retrieved chunks")
                for chunk, score in retrieved:
                    pages = ", ".join(str(p) for p in chunk.page_numbers)
                    with st.expander(f"Chunk {chunk.chunk_id} | Pages {pages} | Score {score:.3f}"):
                        st.write(chunk.text)

            st.subheader("Context used")
            st.code(context, language="text")

        except Exception as exc:
            st.exception(exc)

st.divider()
st.markdown(
    """
**Project summary:** This app turns a PDF into searchable vector chunks, retrieves the most relevant sections with semantic search,
then asks Gemini to produce a grounded answer using only the retrieved context.
"""
)
