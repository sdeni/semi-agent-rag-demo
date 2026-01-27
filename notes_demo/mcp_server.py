from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List

import numpy as np
from mistralai.models import Tool

from .models import Note, note_public_dict
from .provider import LLMProvider, build_notes_tools
from .store import NotesStore


class NotesMCPServer:
    """
    Minimal MCP-style server: exposes tools and executes them.
    The agent decides which tool to call; this layer just runs them.
    """

    def __init__(self, store: NotesStore, provider: LLMProvider):
        self.store = store
        self.provider = provider

        self._tool_handlers: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
            "add_note": self._tool_add_note,
            "list_notes": self._tool_list_notes,
            "search_notes": self._tool_search_notes,
        }
        self._tools: List[Tool] = build_notes_tools()

    # -- Core capabilities --
    def add_note(self, text: str) -> Note:
        title = self.provider.generate_title(text)
        embedding = self.provider.embed_texts([text])[0]
        note = Note(
            id=str(uuid.uuid4())[:8],
            title=title,
            text=text,
            embedding=embedding,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        return self.store.add(note)

    def list_notes(self) -> List[Note]:
        return self.store.list_all()

    def search_notes(self, query: str, top_k: int = 5) -> List[Note]:
        notes = self.store.notes
        if not notes:
            return []

        query_embedding = self.provider.embed_texts([query])[0]
        query_vec = np.array(query_embedding, dtype=float)

        scored: List[tuple[float, Note]] = []
        for note in notes:
            note_vec = np.array(note.embedding, dtype=float)
            denom = np.linalg.norm(query_vec) * np.linalg.norm(note_vec)
            if denom == 0:
                score = 0.0
            else:
                score = float(np.dot(query_vec, note_vec) / denom)
            scored.append((score, note))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        candidates = [note for _, note in scored[:top_k]]

        relevant_ids = set(self.provider.filter_relevant_ids(query, candidates))
        if not relevant_ids:
            return candidates
        return [n for n in candidates if n.id in relevant_ids]

    # -- MCP tool definitions --
    def tools(self) -> List[Tool]:
        return self._tools

    # -- MCP tool execution --
    def execute_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        handler = self._tool_handlers.get(name)
        if not handler:
            return {"error": f"Unknown tool: {name}"}
        return handler(arguments)

    def _tool_add_note(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        text = str(arguments.get("text") or "").strip()
        if not text:
            return {"error": "text is required"}
        note = self.add_note(text)
        return {"note": note_public_dict(note)}

    def _tool_list_notes(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        notes = [note_public_dict(n) for n in self.list_notes()]
        return {"notes": notes, "count": len(notes)}

    def _tool_search_notes(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        query = str(arguments.get("query") or "").strip()
        top_k = int(arguments.get("top_k") or 5)
        if not query:
            return {"error": "query is required"}
        results = [note_public_dict(n) for n in self.search_notes(query, top_k=top_k)]
        return {"results": results, "count": len(results)}
