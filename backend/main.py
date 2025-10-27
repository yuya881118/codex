"""Application entry point for the FastAPI backend."""
from __future__ import annotations

from fastapi import FastAPI

from backend.api.routes import router as script_router

app = FastAPI(title="Script Parser API")
app.include_router(script_router)
