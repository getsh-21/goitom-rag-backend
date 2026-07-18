"""
embedder.py
============================================================
Converts each text chunk into a vector embedding (using Google's
FREE Gemini embedding model) and stores it in a persistent
ChromaDB collection on disk.

WHAT AN EMBEDDING ACTUALLY IS:
A list of floating point numbers representing the semantic
MEANING of a piece of text — not its exact words. Two chunks
about similar topics end up with vectors that are mathematically
close together (small distance), even if they use completely
different words. This is what makes similarity search work in
Step 4: we embed the user's question the same way, then find
which stored chunks are numerically closest to it.

WHY CHROMADB:
It's a lightweight, open-source, FREE vector database that can
run embedded directly inside your Python process (no separate
server needed) and persists to a local folder on disk.

NOTE ON MODEL NAME (fixed 2026-07):
Google deprecated "text-embedding-004" — their current
generally-available embedding model is "gemini-embedding-001".
It has a free tier (no credit card required) with generous
daily limits, more than enough for this project.
============================================================
"""

import os
import shutil
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()  # reads GOOGLE_API_KEY from .env into the environment

# Where the vector database is persisted on disk. This folder gets
# created automatically by Chroma and should be in .gitignore.
CHROMA_PERSIST_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chroma_db"
)
COLLECTION_NAME = "goitom_portfolio"

# Current (2026) generally-available Gemini embedding model.
# 3072-dimensional vectors by default, free tier available.
EMBEDDING_MODEL_NAME = "models/gemini-embedding-001"


def get_embedding_model() -> GoogleGenerativeAIEmbeddings:
    """
    Returns the embedding model client.
    """
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL_NAME)


def build_vector_store(chunks: list[Document], reset: bool = True) -> Chroma:
    """
    Embeds every chunk and stores it in ChromaDB.

    reset=True wipes any existing collection first — important
    for re-ingestion (Step 8's "re-index when the portfolio
    changes"), so stale/deleted content doesn't linger forever
    alongside new content.
    """
    if reset and os.path.exists(CHROMA_PERSIST_DIR):
        shutil.rmtree(CHROMA_PERSIST_DIR)
        print(f"Cleared existing vector store at {CHROMA_PERSIST_DIR}")

    embedding_model = get_embedding_model()

    # Chroma.from_documents does three things internally:
    #   1. Calls the embedding model on every chunk's text
    #   2. Stores each resulting vector alongside its text + metadata
    #   3. Persists everything to CHROMA_PERSIST_DIR on disk
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_PERSIST_DIR,
    )

    print(f"Stored {len(chunks)} chunks in ChromaDB at {CHROMA_PERSIST_DIR}")
    return vector_store


if __name__ == "__main__":
    from scraper import fetch_portfolio_html
    from cleaner import clean_portfolio_html
    from chunker import chunk_sections

    html = fetch_portfolio_html()
    sections = clean_portfolio_html(html)
    chunks = chunk_sections(sections)

    store = build_vector_store(chunks)

    # Quick sanity-check search, proving retrieval works even
    # before Step 4's dedicated retriever module exists.
    results = store.similarity_search("What projects has he built?", k=2)
    print("\n--- Sanity check search results ---")
    for r in results:
        print(f"[{r.metadata['section']}] {r.page_content[:150]}...")