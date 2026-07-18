"""
retriever.py
============================================================
Loads the persisted ChromaDB vector store (built in Step 3) and
performs similarity search against it at query time.

WHY THIS IS SEPARATE FROM embedder.py:
embedder.py WRITES to the vector store (runs occasionally, only
during ingestion). retriever.py READS from it (runs on every
single chat request). Different responsibilities, different
lifecycles — mixing them would make it unclear which code path
runs when.

WHY WE MUST USE THE SAME EMBEDDING MODEL AS INGESTION:
Embeddings from different models live in mathematically
incompatible vector spaces — a query embedded with a different
model would produce meaningless similarity scores against
chunks embedded with gemini-embedding-001. This is a common,
subtle bug in RAG systems, so the model name is centralized
below as a constant instead of being re-typed anywhere else.
============================================================
"""

import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

# Must exactly match the values used in ingestion/embedder.py.
# (Project root is two levels up from this file: app/rag/ -> app/ -> root)
CHROMA_PERSIST_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "chroma_db",
)
COLLECTION_NAME = "goitom_portfolio"
EMBEDDING_MODEL_NAME = "models/gemini-embedding-001"

# Default number of chunks to retrieve per query. 4 is a reasonable
# starting point: enough to cover a multi-part question, not so
# many that irrelevant content dilutes the LLM's context.
DEFAULT_TOP_K = 4

# Empirically-tuned cutoff: relevant queries scored 0.47-0.62 in
# testing, an irrelevant query scored 0.84+. 0.75 sits clearly
# between those two clusters.
RELEVANCE_THRESHOLD = 0.75


def load_vector_store() -> Chroma:
    """
    Connects to the already-persisted ChromaDB collection on disk.
    Does NOT re-embed or re-create anything — just opens what
    ingestion already built.
    """
    if not os.path.exists(CHROMA_PERSIST_DIR):
        raise FileNotFoundError(
            f"No vector store found at {CHROMA_PERSIST_DIR}. "
            "Run 'python ingestion/run_ingestion.py' first."
        )

    embedding_model = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL_NAME)

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=CHROMA_PERSIST_DIR,
    )


def retrieve_relevant_chunks(
    query: str,
    k: int = DEFAULT_TOP_K,
    section_filter: str | None = None,
) -> list[tuple[Document, float]]:
    """
    Runs similarity search for a user query.

    Returns a list of (Document, distance_score) tuples, sorted
    by relevance (lowest distance = most similar, first).

    section_filter: if provided (e.g. "Contact"), only searches
    chunks whose metadata["section"] matches exactly. This is
    METADATA FILTERING — useful when you already know structurally
    which part of the knowledge base is relevant, rather than
    relying purely on semantic similarity.

    Example:
        retrieve_relevant_chunks("how can I reach him?", section_filter="Contact")
    """
    store = load_vector_store()

    # Chroma's filter syntax: {"metadata_key": "value"}
    where_clause = {"section": section_filter} if section_filter else None

    results = store.similarity_search_with_score(
        query,
        k=k,
        filter=where_clause,
    )
    return results


def format_context_for_prompt(results: list[tuple[Document, float]]) -> str:
    """
    Converts retrieved (Document, score) tuples into a single
    formatted text block ready to inject into the LLM prompt.

    Each chunk is clearly labeled with its section, so the LLM
    (and later, source citations in Step 8) can trace which part
    of the portfolio each fact came from.
    """
    if not results:
        return "No relevant information was found in the knowledge base."

    formatted_chunks = []
    for doc, score in results:
        section = doc.metadata.get("section", "Unknown")
        formatted_chunks.append(f"[Source: {section}]\n{doc.page_content}")

    return "\n\n---\n\n".join(formatted_chunks)


def get_filtered_context(
    query: str,
    k: int = DEFAULT_TOP_K,
    section_filter: str | None = None,
) -> str:
    """
    Combines retrieval + relevance filtering + prompt formatting
    in one call. This is what chat.py / chain.py will actually use
    in Steps 5-6, rather than calling retrieve_relevant_chunks()
    directly.

    If NONE of the retrieved chunks beat RELEVANCE_THRESHOLD, we
    don't hand the LLM any context at all — we explicitly tell it
    no relevant information was found. This is stronger than
    relying on the LLM to notice weak context on its own; it makes
    the "refuse to answer" path deterministic instead of hoping the
    model behaves.
    """
    results = retrieve_relevant_chunks(query, k=k, section_filter=section_filter)

    # Keep only chunks that are genuinely relevant enough to trust
    relevant_results = [(doc, score) for doc, score in results if score <= RELEVANCE_THRESHOLD]

    if not relevant_results:
        return "No relevant information was found in the knowledge base for this question."

    return format_context_for_prompt(relevant_results)


if __name__ == "__main__":
    # Test this stage independently:
    #   python app/rag/retriever.py
    test_queries = [
        "What backend skills does he have?",
        "How can I contact Goitom?",
        "What is his favorite food?",  # deliberately irrelevant — see how it behaves
    ]

    for query in test_queries:
        print(f"\n{'='*60}\nQUERY: {query}\n{'='*60}")
        results = retrieve_relevant_chunks(query, k=3)
        for doc, score in results:
            print(f"\n[score: {score:.4f}] [{doc.metadata['section']}]")
            print(doc.page_content[:200], "...")

        # Also show what the threshold-filtered version produces
        print(f"\n--- Filtered context (threshold={RELEVANCE_THRESHOLD}) ---")
        print(get_filtered_context(query, k=3))