"""
chunker.py
============================================================
Splits each section's clean text into smaller overlapping
chunks, each tagged with metadata.

WHY CHUNKING IS NECESSARY:
Embedding models and LLM context windows work better with
smaller, focused pieces of text rather than one giant blob per
section. A user asking "what backend skills does he have" should
retrieve a small, precise chunk about backend skills — not the
entire Skills section mixed with Frontend, AI, and Leadership
text diluting the match.

WHY OVERLAP (chunk_overlap) MATTERS:
Without overlap, a sentence that happens to fall exactly on a
chunk boundary gets split in half, and neither half alone makes
sense to the embedding model or the LLM. A moderate overlap (e.g.
50 characters) ensures context isn't abruptly cut.

WHY METADATA MATTERS:
Each chunk carries its source section name and the portfolio URL.
This is what powers "source citations" in Step 8, and lets Step 4
filter retrieval by section if needed.
============================================================
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

PORTFOLIO_URL = "https://goitom-portfolio.netlify.app/"

# RecursiveCharacterTextSplitter tries to split on paragraph breaks
# first, then sentences, then words — only falling back to a hard
# character cut as a last resort. This keeps chunks semantically
# coherent instead of cutting mid-sentence whenever possible.
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,       # target size per chunk, in characters
    chunk_overlap=50,     # characters shared between consecutive chunks
    separators=["\n\n", "\n", ". ", " ", ""],
)


def chunk_sections(sections_text: dict[str, str]) -> list[Document]:
    """
    Takes the {section_label: text} dict from cleaner.py and
    returns a flat list of LangChain Document objects, each with
    .page_content (the chunk text) and .metadata (section, source
    URL, chunk index).
    """
    all_chunks: list[Document] = []

    for section_label, text in sections_text.items():
        if not text.strip():
            continue

        # Split just this section's text into pieces
        pieces = text_splitter.split_text(text)

        for i, piece in enumerate(pieces):
            doc = Document(
                page_content=piece,
                metadata={
                    "section": section_label,
                    "source": PORTFOLIO_URL,
                    "chunk_index": i,
                },
            )
            all_chunks.append(doc)

    return all_chunks


if __name__ == "__main__":
    from scraper import fetch_portfolio_html
    from cleaner import clean_portfolio_html

    html = fetch_portfolio_html()
    sections = clean_portfolio_html(html)
    chunks = chunk_sections(sections)

    print(f"Created {len(chunks)} chunks total.\n")
    for chunk in chunks[:5]:
        print(f"[{chunk.metadata['section']} #{chunk.metadata['chunk_index']}]")
        print(chunk.page_content)
        print("---")