from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import List

from .models import Note


class NotesStore:
    def __init__(self, path: str):
        self.path = path
        self.notes: List[Note] = []
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.path):
            self.notes = []
            return
        with open(self.path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.notes = [Note(**item) for item in payload.get("notes", [])]

    def _save(self) -> None:
        payload = {"notes": [asdict(n) for n in self.notes]}
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=True)

    def add(self, note: Note) -> Note:
        self.notes.append(note)
        self._save()
        return note

    def list_all(self) -> List[Note]:
        return sorted(self.notes, key=lambda n: n.created_at, reverse=True)
