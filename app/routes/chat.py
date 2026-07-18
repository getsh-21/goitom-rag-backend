"""
chat.py
============================================================
POST /api/chat -- the main endpoint the widget talks to.

STEP 6 STATE: calls the real RAG pipeline (app/rag/chain.py)
instead of returning a dummy echo. The route signature and
response shape are unchanged from Step 2 -- this is why
designing the contract early paid off: the frontend needs zero
changes.
============================================================
"""

from fastapi import APIRouter, HTTPException
from app.models.schemas import ChatRequest, ChatResponse, SourceReference
from app.rag.chain import generate_answer
import uuid

router = APIRouter()


@router.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
async def chat_endpoint(request: ChatRequest) -> ChatResponse:
    """
    Receives a user message, runs it through the RAG pipeline
    (retrieve -> build prompt -> call LLM), and returns a grounded
    answer with source references.
    """
    session_id = request.session_id or str(uuid.uuid4())

    try:
        result = generate_answer(request.message)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate a response: {str(e)}",
        )

    sources = [
        SourceReference(section=s["section"], excerpt=s["excerpt"])
        for s in result["sources"]
    ]

    return ChatResponse(
        answer=result["answer"],
        sources=sources,
        session_id=session_id,
    )