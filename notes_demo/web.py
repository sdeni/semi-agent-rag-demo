from __future__ import annotations

from typing import Any, Dict, List

from flask import Flask, redirect, render_template_string, request, url_for, render_template

from .agent import run_agent_turn
from .config import Settings
from .mcp_server import NotesMCPServer
from .models import note_public_dict
from .provider import MistralProvider
from .store import NotesStore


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


def create_app(settings: Settings) -> Flask:
    app = Flask(__name__)

    provider = MistralProvider(
        api_key=settings.mistral_api_key,
        chat_model=settings.mistral_chat_model,
        embed_model=settings.mistral_embed_model,
    )
    store = NotesStore(settings.data_path)
    mcp = NotesMCPServer(store=store, provider=provider)

    chat_history: List[Dict[str, Any]] = []
    last_traces: List[Dict[str, Any]] = []

    @app.get("/")
    def index():
        notes = mcp.list_notes()

        return render_template_string(
            PAGE_TEMPLATE,
            conversation=chat_history,
            traces=last_traces,
            notes=[note_public_dict(n) for n in notes],
        )

    @app.post("/chat")
    def chat():
        nonlocal chat_history, last_traces

        user_input = str(request.form.get("message") or "").strip()
        if user_input:
            chat_history, last_traces, _ = run_agent_turn(
                provider=provider,
                mcp=mcp,
                chat_history=chat_history,
                user_input=user_input,
            )
        return redirect(url_for("index"))

    @app.post("/reset")
    def reset_chat():
        nonlocal chat_history, last_traces
        chat_history = []
        last_traces = []
        return redirect(url_for("index"))

    return app
