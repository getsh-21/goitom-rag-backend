"""
run_ingestion.py
============================================================
Single command-line entrypoint that runs the entire ingestion
pipeline end to end: scrape → clean → chunk → embed → store.

WHEN TO RUN THIS:
  - Once now, to build the initial knowledge base
  - Any time you update content on goitom-portfolio.netlify.app
    (new project, updated skills, etc.) — re-run this to refresh
    the chatbot's knowledge (this is the "re-indexing" workflow
    referenced in Step 8)

USAGE:
    python ingestion/run_ingestion.py
============================================================
"""

from scraper import fetch_portfolio_html, PORTFOLIO_URL
from cleaner import clean_portfolio_html
from chunker import chunk_sections
from embedder import build_vector_store


def run_full_ingestion():
    print(f"Step 1/4 — Scraping {PORTFOLIO_URL} ...")
    html = fetch_portfolio_html()
    print(f"  Fetched {len(html)} characters.\n")

    print("Step 2/4 — Cleaning HTML into section text ...")
    sections = clean_portfolio_html(html)
    for label, text in sections.items():
        print(f"  {label}: {len(text)} characters")
    print()

    print("Step 3/4 — Chunking sections ...")
    chunks = chunk_sections(sections)
    print(f"  Created {len(chunks)} chunks total.\n")

    print("Step 4/4 — Embedding and storing in ChromaDB ...")
    build_vector_store(chunks, reset=True)

    print("\n✅ Ingestion complete. The knowledge base is ready for Step 4 (retrieval).")


if __name__ == "__main__":
    run_full_ingestion()