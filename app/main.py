"""
main.py
============================================================
FastAPI application entrypoint. This is the file uvicorn runs.

Responsibilities:
  1. Create the FastAPI app instance
  2. Configure CORS so the Netlify-hosted widget can call this API
  3. Mount the route modules (health, chat)
============================================================
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routes import health, chat

app = FastAPI(
    title="Goitom Portfolio RAG Chatbot API",
    description="Backend API powering the RAG chatbot widget on goitom-portfolio.netlify.app",
    version="0.1.0",
)

# ============================================================
# CORS CONFIGURATION
# ============================================================
# WHY THIS IS NEEDED:
# Your widget runs on https://goitom-portfolio.netlify.app (or
# http://localhost during dev). This API runs on a DIFFERENT
# origin (onrender.com, or localhost:8000). Browsers block
# cross-origin fetch() calls by default unless the SERVER
# explicitly whitelists the calling origin via CORS headers.
#
# allow_origins: settings.cors_origins_list comes from the
# ALLOWED_ORIGINS env var (comma-separated), so you can change
# which frontends are allowed without touching code — just
# update the .env / Render env var.
#
# allow_credentials=True: allows cookies/auth headers to be sent
# cross-origin, if we need that later (not used yet in Step 2).
#
# allow_methods/allow_headers=["*"]: permissive for now since
# this is a single-purpose API with no auth yet. In a larger
# system you'd lock this down further.
# ============================================================
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# ROUTE MOUNTING
# ============================================================
# Each router is defined in its own file (routes/health.py,
# routes/chat.py) and included here. This keeps main.py as a
# clean assembly point rather than a dumping ground for every
# endpoint's logic.
# ============================================================
app.include_router(health.router)
app.include_router(chat.router)


@app.get("/", tags=["System"])
async def root():
    """
    Root endpoint — just a friendly landing message so visiting
    the bare API URL in a browser doesn't show a confusing 404.
    """
    return {
        "message": "Goitom Portfolio RAG Chatbot API is running.",
        "docs": "/docs",
    }