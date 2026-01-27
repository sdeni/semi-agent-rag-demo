from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import List, Protocol

import numpy as np
from dotenv import load_dotenv
from flask import Flask, redirect, render_template_string, request, url_for
from mistralai import Mistral


# ---- Configuration ----
load_dotenv()

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")
MISTRAL_CHAT_MODEL = os.getenv("MISTRAL_CHAT_MODEL", "mistral-small-latest")
MISTRAL_EMBED_MODEL = os.getenv("MISTRAL_EMBED_MODEL", "mistral-embed")

DATA_PATH = os.getenv("NOTES_DATA_PATH", "notes.json")


# ---- Provider Abstraction (minimally coupled to Mistral) ----
class LLMProvider(Protocol):
    def generate_title(self, text: str) -> str:
        ...

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        ...

    def filter_relevant_ids(self, query: str, candidates: List["Note"]) -> List[str]:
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
        # The SDK returns a structured response; we keep parsing minimal for demo.
        return response.choices[0].message.content or ""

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

    def filter_relevant_ids(self, query: str, candidates: List["Note"]) -> List[str]:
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
            # Fallback: if the model doesn't return valid JSON, keep all candidates.
            return [n.id for n in candidates]


# ---- Data Model and Storage ----
@dataclass
class Note:
    id: str
    title: str
    text: str
    embedding: List[float]
    created_at: str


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
        # Newest first to make the demo feel more alive.
        return sorted(self.notes, key=lambda n: n.created_at, reverse=True)


# ---- MCP-style Server (tool layer) ----
class NotesMCPServer:
    """
    Minimal MCP-style server: a thin tool layer over storage + provider.
    This is intentionally simple and framework-free for teaching purposes.
    """

    def __init__(self, store: NotesStore, provider: LLMProvider):
        self.store = store
        self.provider = provider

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


# ---- Flask App ----
app = Flask(__name__)

provider = MistralProvider(
    api_key=MISTRAL_API_KEY,
    chat_model=MISTRAL_CHAT_MODEL,
    embed_model=MISTRAL_EMBED_MODEL,
)
store = NotesStore(DATA_PATH)
mcp = NotesMCPServer(store=store, provider=provider)


PAGE_TEMPLATE = """
<!doctype html>
<title>Notes MCP Demo</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 900px; margin: 2rem auto; }
  h1 { margin-bottom: 0.25rem; }
  .muted { color: #666; margin-top: 0; }
  form { margin: 1.25rem 0; padding: 1rem; border: 1px solid #ddd; border-radius: 8px; }
  textarea, input[type=text] { width: 100%; padding: 0.5rem; font-size: 1rem; }
  button { margin-top: 0.5rem; padding: 0.5rem 0.9rem; font-size: 1rem; }
  .note { border: 1px solid #eee; border-radius: 8px; padding: 0.75rem 1rem; margin: 0.75rem 0; }
  .note-title { margin: 0 0 0.25rem; }
  .note-meta { color: #777; font-size: 0.9rem; margin: 0 0 0.5rem; }
  .badge { display: inline-block; padding: 0.1rem 0.4rem; border-radius: 999px; background: #f2f2f2; font-size: 0.8rem; }
</style>

<h1>Notes MCP Demo</h1>
<p class="muted">Single user, in-memory store + JSON persistence, LLM titles, embeddings search.</p>

<form method="post" action="{{ url_for('add_note') }}">
  <h3>Add Note</h3>
  <textarea name="text" rows="4" placeholder="Write your note here..." required></textarea>
  <button type="submit">Add Note</button>
</form>

<form method="get" action="{{ url_for('index') }}">
  <h3>Search Notes</h3>
  <input type="text" name="q" value="{{ query }}" placeholder="e.g., partner preferences in food" />
  <button type="submit">Search</button>
</form>

{% if query %}
  <h2>Results for: "{{ query }}"</h2>
  {% if results %}
    {% for note in results %}
      <div class="note">
        <h3 class="note-title">{{ note.title }}</h3>
        <p class="note-meta">{{ note.created_at }} • <span class="badge">{{ note.id }}</span></p>
        <div>{{ note.text }}</div>
      </div>
    {% endfor %}
  {% else %}
    <p>No matching notes found.</p>
  {% endif %}
  <hr />
{% endif %}

<h2>All Notes</h2>
{% if notes %}
  {% for note in notes %}
    <div class="note">
      <h3 class="note-title">{{ note.title }}</h3>
      <p class="note-meta">{{ note.created_at }} • <span class="badge">{{ note.id }}</span></p>
      <div>{{ note.text }}</div>
    </div>
  {% endfor %}
{% else %}
  <p>No notes yet. Add one above.</p>
{% endif %}
"""


@app.get("/")
def index():
    query = (request.args.get("q") or "").strip()
    results: List[Note] = []
    if query:
        results = mcp.search_notes(query)
    notes = mcp.list_notes()
    return render_template_string(PAGE_TEMPLATE, notes=notes, results=results, query=query)


@app.post("/add")
def add_note():
    text = (request.form.get("text") or "").strip()
    if text:
        mcp.add_note(text)
    return redirect(url_for("index"))


if __name__ == "__main__":
    if not MISTRAL_API_KEY:
        raise RuntimeError("MISTRAL_API_KEY is not set. Put it in your .env file.")

    app.run(debug=True, port=5001)
