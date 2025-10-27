"""FastAPI routes for script parsing services."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, UploadFile

from backend.services.script_parser import beats_to_json, parse_script

router = APIRouter()


@router.post("/scripts/parse")
async def parse_script_endpoint(file: UploadFile):
    """Accept an uploaded text file and return its beat sheet representation."""

    if not file.filename or not file.filename.lower().endswith(".txt"):
        raise HTTPException(status_code=400, detail="Only .txt files are supported.")

    content = await file.read()
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="Unable to decode file as UTF-8.") from exc

    beats = parse_script(text)
    return {"beats": beats_to_json(beats)}
