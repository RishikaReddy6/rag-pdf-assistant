# 📄 PDF RAG Assistant

A simple end-to-end Retrieval-Augmented Generation (RAG) application that allows users to upload a PDF and ask questions about its content.

The app retrieves relevant sections using vector search and generates grounded answers using Google's Gemini model.

---

## 🚀 Features

* Upload and process PDF documents
* Automatic text chunking and embedding generation
* Semantic search using FAISS
* Context-aware answer generation using Gemini
* Source-aware responses (shows retrieved chunks)
* Clean Streamlit interface

---

## 🧠 How It Works

1. **Input**

   * User uploads a PDF
   * User asks a question

2. **Processing**

   * PDF is split into smaller chunks
   * Each chunk is converted into embeddings using Gemini
   * FAISS stores and indexes these embeddings
   * Relevant chunks are retrieved based on the query

3. **Output**

   * Gemini generates an answer using retrieved context
   * Supporting chunks are shown for transparency

---

## 🛠️ Tech Stack

* **Frontend/UI**: Streamlit
* **LLM**: Google Gemini
* **Embeddings**: Gemini Embedding Model
* **Vector Database**: FAISS
* **Language**: Python

---

## ⚙️ Installation

```bash
pip install streamlit google-genai pypdf faiss-cpu numpy
```

Set your Gemini API key:

```bash
# Mac/Linux
export GEMINI_API_KEY="your_api_key"

# Windows (PowerShell)
$env:GEMINI_API_KEY="your_api_key"
```

---

## ▶️ Run the App

```bash
streamlit run streamlit_rag_pdf_assistant.py
```

---

## 📌 Example Use Cases

* Study assistant for PDFs
* Research paper summarization
* Document-based Q&A
* Quick information retrieval from long documents

---

## 📈 Future Improvements

* Multi-document support
* Chat history
* Deployment (Streamlit Cloud / AWS)
* Better evaluation and response accuracy

---

## 👤 Author

Armoor Rishika Reddy
