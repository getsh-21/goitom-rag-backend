"""
health.py
============================================================
GET /health — a minimal endpoint that just confirms the server
process is up and responding.

WHY THIS FILE EXISTS:
Render (and most hosting platforms) periodically pings a health
endpoint to decide whether your service is alive or needs to be
restarted. It's also the fastest way for YOU to sanity-check a
deployment without touching the real chat logic.
============================================================
"""

from fastapi import APIRouter
from app.models.schemas import HealthResponse
from app.config import settings

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """
    Returns a simple OK status plus which environment is running.
    No dependencies, no database calls — this must stay fast and
    always succeed, or Render will think the service is down.
    """
    return HealthResponse(status="ok", environment=settings.environment)