"""
chain.py
============================================================
Orchestrates the full RAG pipeline for one chat turn:
  1. Retrieve relevant context (retriever.py, Step 4)
  2. Build the grounded prompt (prompt_builder.py, Step 4)
  3. Call the Gemini chat model to generate the final answer

WHY THIS FILE IS SEPARATE FROM routes/chat.py:
chat.py is the HTTP layer (parses requests, returns responses).
This file is the AI orchestration layer. Keeping them apart means
the RAG logic is testable and reusable independent of FastAPI.

NOTE ON MODEL NAME (fixed 2026-07):
"gemini-2.0-flash" was moved to a legacy free-tier bucket that
Google now caps at limit:0 for new API keys — it looks like a
quota error but is really a deprecated-model issue. The current
supported free-tier chat model is "gemini-2.5-flash". If you hit
rate limits on this (free tier allows a limited number of
requests per day), "gemini-2.5-flash-lite" has higher daily
limits at slightly lower quality — a reasonable fallback.
============================================================
"""

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

from app.rag.retriever import get_filtered_context, retrieve_relevant_chunks
from app.rag.prompt_builder import build_prompt

load_dotenv()

CHAT_MODEL_NAME =CHAT_MODEL_NAME = "gemini-flash-latest"

# Low temperature = favors the most contextually-supported answer
# over creative variation. This is the third layer of hallucination
# prevention (alongside retrieval scoping and the explicit refusal
# instruction in prompt_builder.py).
TEMPERATURE = 0.2


def get_chat_model() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=CHAT_MODEL_NAME,
        temperature=TEMPERATURE,
    )


def generate_answer(user_question: str, k: int = 4) -> dict:
    """
    Runs the complete RAG pipeline for one user question.

    Returns a dict with:
      - "answer": the LLM's generated response text
      - "sources": list of section names actually used as context
                    (empty if nothing relevant was found)
    """
    raw_results = retrieve_relevant_chunks(user_question, k=k)
    context = get_filtered_context(user_question, k=k)

    used_sources = []
    if context != "No relevant information was found in the knowledge base for this question.":
        seen_sections = set()
        for doc, score in raw_results:
            section = doc.metadata.get("section", "Unknown")
            if section not in seen_sections and score <= 0.60:
                seen_sections.add(section)
                used_sources.append({
                    "section": section,
                    "excerpt": doc.page_content[:150],
                })

    messages = build_prompt(user_question, context)

    chat_model = get_chat_model()
    response = chat_model.invoke(messages)

    return {
        "answer": response.content,
        "sources": used_sources,
    }


if __name__ == "__main__":
    test_questions = [
        "What projects has Goitom built?",
        "What is his favorite food?",
    ]

    for question in test_questions:
        print(f"\n{'='*60}\nQ: {question}\n{'='*60}")
        result = generate_answer(question)
        print(f"A: {result['answer']}")
        print(f"Sources: {[s['section'] for s in result['sources']]}")