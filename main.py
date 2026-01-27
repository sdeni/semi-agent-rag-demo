from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Protocol

import numpy as np
from dotenv import load_dotenv
from flask import Flask, redirect, render_template_string, request, url_for
from mistralai import Mistral
from mistralai.models import Function, Tool


# ---- Configuration ----
load_dotenv()

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")
MISTRAL_CHAT_MODEL = os.getenv("MISTRAL_CHAT_MODEL", "mistral-small-latest")
MISTRAL_EMBED_MODEL = os.getenv("MISTRAL_EMBED_MODEL", "mistral-embed")

DATA_PATH = os.getenv("NOTES_DATA_PATH", "notes.json")


# ---- Provider Abstraction (minimally coupled to Mistral) ----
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
        # Convert the structured assistant message into a plain dict for simpler handling.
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
            return [n.id for n in candidates]


# ---- Data Model and Storage ----
@dataclass
class Note:
    id: str
    title: str
    text: str
    embedding: List[float]
    created_at: str


def _note_public_dict(note: Note) -> Dict[str, Any]:
    return {
        "id": note.id,
        "title": note.title,
        "text": note.text,
        "created_at": note.created_at,
    }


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


# ---- MCP-style Server (tool layer) ----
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
                    description="List all notes. Use when the user asks to see all the nodes.",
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
        return {"note": _note_public_dict(note)}

    def _tool_list_notes(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        notes = [_note_public_dict(n) for n in self.list_notes()]
        return {"notes": notes, "count": len(notes)}

    def _tool_search_notes(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        query = str(arguments.get("query") or "").strip()
        top_k = int(arguments.get("top_k") or 5)
        if not query:
            return {"error": "query is required"}
        results = [_note_public_dict(n) for n in self.search_notes(query, top_k=top_k)]
        return {"results": results, "count": len(results)}


# ---- Agent loop: model decides which tools to call ----
SYSTEM_PROMPT = (
    "You are a helpful notes assistant. "
    "You can save notes, list notes, and search notes using tools. "
    "Decide when to call tools. "
    "When you save something, call add_note. "
    "When you need to recall something, call search_notes. "
    "When asked what exists, call list_notes. "
    "After using tools, respond with a short, clear answer."
)


def _parse_tool_arguments(raw_args: Any) -> Dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            return json.loads(raw_args)
        except json.JSONDecodeError:
            return {}
    return {}


def run_agent_turn(
    provider: LLMProvider,
    mcp: NotesMCPServer,
    chat_history: List[Dict[str, Any]],
    user_input: str,
    max_steps: int = 6,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """
    Runs a single agent turn with tool-calling.
    Returns: updated_history, tool_traces, final_answer
    """
    tool_traces: List[Dict[str, Any]] = []

    messages: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(chat_history)
    messages.append({"role": "user", "content": user_input})

    tools = mcp.tools()

    final_answer = ""

    for _ in range(max_steps):
        assistant_msg = provider.chat_with_tools(messages=messages, tools=tools, temperature=0.1)
        tool_calls = assistant_msg.get("tool_calls") or []

        if tool_calls:
            # Record the assistant tool call message.
            messages.append(
                {
                    "role": "assistant",
                    "content": assistant_msg.get("content"),
                    "tool_calls": tool_calls,
                }
            )

            # Execute each tool and append tool messages.
            for tc in tool_calls:
                fn = (tc.get("function") or {})
                tool_name = fn.get("name") or ""
                arguments = _parse_tool_arguments(fn.get("arguments"))

                result = mcp.execute_tool(tool_name, arguments)
                tool_traces.append(
                    {
                        "tool": tool_name,
                        "arguments": arguments,
                        "result": result,
                    }
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id"),
                        "name": tool_name,
                        "content": json.dumps(result, ensure_ascii=True),
                    }
                )
            continue

        # No tool calls: we have a final assistant response.
        final_answer = str(assistant_msg.get("content") or "").strip()
        messages.append({"role": "assistant", "content": final_answer})
        break

    # Persist only the non-system part of the updated conversation.
    updated_history = messages[1:]
    return updated_history, tool_traces, final_answer


# ---- Flask App ----
app = Flask(__name__)

provider = MistralProvider(
    api_key=MISTRAL_API_KEY,
    chat_model=MISTRAL_CHAT_MODEL,
    embed_model=MISTRAL_EMBED_MODEL,
)
store = NotesStore(DATA_PATH)
mcp = NotesMCPServer(store=store, provider=provider)

# In-memory conversation state for demo purposes.
CHAT_HISTORY: List[Dict[str, Any]] = []
LAST_TRACES: List[Dict[str, Any]] = []


PAGE_TEMPLATE = """
<!doctype html>
<title>Notes MCP Agent Demo</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 980px; margin: 2rem auto; }
  h1 { margin-bottom: 0.25rem; }
  .muted { color: #666; margin-top: 0; }
  form { margin: 1.25rem 0; padding: 1rem; border: 1px solid #ddd; border-radius: 8px; }
  input[type=text] { width: 100%; padding: 0.6rem; font-size: 1.05rem; }
  button { margin-top: 0.6rem; padding: 0.55rem 1rem; font-size: 1rem; }
  .row { display: grid; grid-template-columns: 2fr 1fr; gap: 1.25rem; }
  .panel { border: 1px solid #eee; border-radius: 8px; padding: 0.75rem 1rem; }
  .msg { padding: 0.6rem 0.75rem; border-radius: 8px; margin: 0.5rem 0; }
  .user { background: #f6f8ff; }
  .assistant { background: #f7f7f7; }
  pre { white-space: pre-wrap; word-break: break-word; background: #fafafa; padding: 0.6rem; border-radius: 6px; border: 1px solid #eee; }
  .note { border: 1px solid #eee; border-radius: 8px; padding: 0.6rem 0.8rem; margin: 0.5rem 0; }
  .note-title { margin: 0 0 0.2rem; font-size: 1rem; }
  .note-meta { color: #777; font-size: 0.85rem; margin: 0 0 0.4rem; }
  .badge { display: inline-block; padding: 0.08rem 0.45rem; border-radius: 999px; background: #f2f2f2; font-size: 0.78rem; }
</style>

<h1>Notes MCP Agent Demo</h1>
<p class="muted">Single input. The model decides which MCP-style tool(s) to call.</p>

<form method="post" action="{{ url_for('chat') }}">
  <label for="message"><strong>Ask or tell the notes assistant</strong></label>
  <input id="message" type="text" name="message" placeholder="e.g., Remember: Anna dislikes mushrooms. Or: What did I write about food?" required />
  <button type="submit">Send</button>
</form>

<div class="row">
  <div class="panel">
    <h2>Conversation</h2>
    {% if conversation %}
      {% for msg in conversation %}
        {% if msg.role == 'user' %}
          <div class="msg user"><strong>You:</strong> {{ msg.content }}</div>
        {% elif msg.role == 'assistant' and msg.content %}
          <div class="msg assistant"><strong>Assistant:</strong> {{ msg.content }}</div>
        {% endif %}
      {% endfor %}
    {% else %}
      <p>No conversation yet.</p>
    {% endif %}
  </div>

  <div class="panel">
    <h2>Tool Trace</h2>
    {% if traces %}
      {% for t in traces %}
        <p><strong>{{ t.tool }}</strong></p>
        <pre>args = {{ t.arguments | tojson }}</pre>
        <pre>result = {{ t.result | tojson }}</pre>
      {% endfor %}
    {% else %}
      <p>No tools called on the last turn.</p>
    {% endif %}
  </div>
</div>

<div class="panel" style="margin-top: 1.25rem;">
  <h2>All Notes (Raw Store)</h2>
  {% if notes %}
    {% for note in notes %}
      <div class="note">
        <h3 class="note-title">{{ note.title }}</h3>
        <p class="note-meta">{{ note.created_at }} • <span class="badge">{{ note.id }}</span></p>
        <div>{{ note.text }}</div>
      </div>
    {% endfor %}
  {% else %}
    <p>No notes yet.</p>
  {% endif %}
</div>

<form method="post" action="{{ url_for('reset_chat') }}" style="margin-top: 1rem;">
  <button type="submit">Reset Conversation</button>
</form>
"""


@app.get("/")
def index():
    notes = mcp.list_notes()
    return render_template_string(
        PAGE_TEMPLATE,
        conversation=CHAT_HISTORY,
        traces=LAST_TRACES,
        notes=[_note_public_dict(n) for n in notes],
    )


@app.post("/chat")
def chat():
    global CHAT_HISTORY, LAST_TRACES

    user_input = str(request.form.get("message") or "").strip()
    if user_input:
        CHAT_HISTORY, LAST_TRACES, _ = run_agent_turn(
            provider=provider,
            mcp=mcp,
            chat_history=CHAT_HISTORY,
            user_input=user_input,
        )
    return redirect(url_for("index"))


@app.post("/reset")
def reset_chat():
    global CHAT_HISTORY, LAST_TRACES
    CHAT_HISTORY = []
    LAST_TRACES = []
    return redirect(url_for("index"))


if __name__ == "__main__":
    if not MISTRAL_API_KEY:
        raise RuntimeError("MISTRAL_API_KEY is not set. Put it in your .env file.")

    # Use debug=False to avoid the reloader spawning extra processes during demos.
    app.run(debug=False, port=5001)
