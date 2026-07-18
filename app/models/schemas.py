"""
schemas.py
============================================================
Pydantic models defining the exact shape of every request and
response body the API accepts/returns.

WHY THIS FILE EXISTS:
FastAPI uses these models to auto-validate incoming JSON (reject
malformed requests before your route code even runs) and to
auto-generate the Swagger UI documentation and example payloads.
Without typed schemas, you'd be manually checking
`if "message" not in request_body` everywhere — error-prone and
undocumented.
============================================================
"""

from pydantic import BaseModel, Field
from typing import Optional


class ChatRequest(BaseModel):
    """
    Shape of the JSON body the frontend widget sends to POST /api/chat.
    """
    message: str = Field(
        ...,  # "..." means this field is REQUIRED, no default
        min_length=1,
        max_length=1000,
        description="The user's chat message.",
        examples=["What projects has Goitom built?"],
    )
    session_id: Optional[str] = Field(
        default=None,
        description=(
            "A client-generated ID that groups messages into a single "
            "conversation. Optional for now — becomes important in "
            "Step 8 when we add conversation memory."
        ),
        examples=["a1b2c3d4"],
    )


class SourceReference(BaseModel):
    """
    One retrieved knowledge-base chunk that informed the answer.
    Empty/unused until Step 4 (retrieval), but defined now so the
    response shape doesn't change later — the frontend can already
    code against this structure.
    """
    section: str = Field(description="Which portfolio section this came from, e.g. 'Projects'.")
    excerpt: str = Field(description="A short snippet of the source text.")


class ChatResponse(BaseModel):
    """
    Shape of the JSON body the backend sends back to the widget.
    """
    answer: str = Field(description="The assistant's reply text.")
    sources: list[SourceReference] = Field(
        default_factory=list,
        description="Portfolio sections used to generate the answer (empty until Step 4).",
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Echoed back so the frontend can persist it for the next message.",
    )


class HealthResponse(BaseModel):
    """
    Shape of the response for GET /health — used by Render's health
    checks and by you, to quickly confirm the server is alive.
    """
    status: str = Field(examples=["ok"])
    environment: str = Field(examples=["development"])