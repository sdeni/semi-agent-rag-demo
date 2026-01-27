from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class Note:
    id: str
    title: str
    text: str
    embedding: List[float]
    created_at: str


def note_public_dict(note: Note) -> Dict[str, Any]:
    return {
        "id": note.id,
        "title": note.title,
        "text": note.text,
        "created_at": note.created_at,
    }
