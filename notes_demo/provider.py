from __future__ import annotations

import json
from typing import Any, Dict, List, Protocol

from mistralai import Mistral
from mistralai.models import Function, Tool

from .models import Note


class LLMProvider(Protocol):
    def chat_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Tool],
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> Dict[str, Any]:
        ...

    def generate_title(self, text: str) -> str:
        ...

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        ...

    def filter_relevant_ids(self, query: str, candidates: List[Note]) -> List[str]:
        ...


class MistralProvider:
    def __init__(self, api_key: str, chat_model: str, embed_model: str):
        self.client = Mistral(api_key=api_key)
        self.chat_model = chat_model
        self.embed_model = embed_model

    def _chat(self, system: str, user: str, temperature: float = 0.2, max_tokens: int = 128) -> str:
        response = self.client.chat.complete(
            model=self.chat_model,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return response.choices[0].message.content or ""

    def chat_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Tool],
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> Dict[str, Any]:
        response = self.client.chat.complete(
            model=self.chat_model,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=messages,
            tools=tools,
        )
        msg = response.choices[0].message
        payload: Dict[str, Any] = {
            "role": "assistant",
            "content": msg.content,
        }
        if msg.tool_calls:
            payload["tool_calls"] = [tc.model_dump() for tc in msg.tool_calls]
        return payload

    def generate_title(self, text: str) -> str:
        system = (
            "You create short, clear note titles. "
            "Return only the title, with no quotes or extra text."
        )
        user = f"Create a concise title for this note:\n\n{text[:2000]}"
        title = self._chat(system, user, temperature=0.3, max_tokens=32).strip()
        return title or "Untitled note"

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        response = self.client.embeddings.create(
            model=self.embed_model,
            inputs=texts,
        )
        return [item.embedding for item in response.data]

    def filter_relevant_ids(self, query: str, candidates: List[Note]) -> List[str]:
        if not candidates:
            return []

        candidates_payload = [
            {
                "id": n.id,
                "title": n.title,
                "text": n.text[:800],
            }
            for n in candidates
        ]
        system = (
            "You are a careful search assistant. "
            "Given a user query and candidate notes, select only truly relevant ones. "
            "Return JSON only, in the form: {\"relevant_ids\": [\"id1\", \"id2\"]}."
        )
        user = (
            "User query:\n"
            f"{query}\n\n"
            "Candidate notes (JSON):\n"
            f"{json.dumps(candidates_payload, ensure_ascii=True)}"
        )

        raw = self._chat(system, user, temperature=0.0, max_tokens=256).strip()
        try:
            parsed = json.loads(raw)
            ids = parsed.get("relevant_ids", [])
            return [i for i in ids if isinstance(i, str)]
        except json.JSONDecodeError:
            return [n.id for n in candidates]


def build_notes_tools() -> List[Tool]:
    """Tool schema definitions kept separate for clarity in demos."""
    return [
        Tool(
            type="function",
            function=Function(
                name="add_note",
                description="Add a new note from free text. Use when the user is writing or saving something.",
                parameters={
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "The note text to save."}
                    },
                    "required": ["text"],
                },
            ),
        ),
        Tool(
            type="function",
            function=Function(
                name="list_notes",
                description="List all notes. Use when the user asks what notes exist.",
                parameters={
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            ),
        ),
        Tool(
            type="function",
            function=Function(
                name="search_notes",
                description="Search notes by meaning. Use when the user is trying to recall something.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "The search query."},
                        "top_k": {
                            "type": "integer",
                            "description": "How many candidates to consider (default 5).",
                            "default": 5,
                        },
                    },
                    "required": ["query"],
                },
            ),
        ),
    ]
