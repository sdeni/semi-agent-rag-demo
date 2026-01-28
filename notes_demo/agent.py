from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Tuple

from .mcp_server import NotesMCPServer
from .provider import LLMProvider


logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a helpful notes assistant. "
    "You can save notes, list notes, and search notes using tools. "
    "Decide when to call tools. "
    "When you save something, call add_note. "
    "When you need to recall something, call search_notes. "
    "When asked what exists, call list_notes. "
    "After using tools, respond with a short, clear answer."
)


def parse_tool_arguments(raw_args: Any) -> Dict[str, Any]:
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
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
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
            messages.append(
                {
                    "role": "assistant",
                    "content": assistant_msg.get("content"),
                    "tool_calls": tool_calls,
                }
            )

            for tc in tool_calls:
                fn = (tc.get("function") or {})
                tool_name = fn.get("name") or ""
                arguments = parse_tool_arguments(fn.get("arguments"))

                result = mcp.execute_tool(tool_name, arguments)
                tool_traces.append(
                    {
                        "tool": tool_name,
                        "arguments": arguments,
                        "result": result,
                    }
                )

                logger.info(f"Executed tool {tool_name}: {arguments} -> {result}")

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id"),
                        "name": tool_name,
                        "content": json.dumps(result, ensure_ascii=True),
                    }
                )
            continue

        final_answer = str(assistant_msg.get("content") or "").strip()
        messages.append({"role": "assistant", "content": final_answer})
        break

    updated_history = messages[1:]
    return updated_history, tool_traces, final_answer
