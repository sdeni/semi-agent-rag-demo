from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    mistral_api_key: str
    mistral_chat_model: str = "mistral-small-latest"
    mistral_embed_model: str = "mistral-embed"
    data_path: str = "notes.json"
    port: int = 5001


def get_settings() -> Settings:
    return Settings(
        mistral_api_key=os.getenv("MISTRAL_API_KEY", ""),
        mistral_chat_model=os.getenv("MISTRAL_CHAT_MODEL", "mistral-small-latest"),
        mistral_embed_model=os.getenv("MISTRAL_EMBED_MODEL", "mistral-embed"),
        data_path=os.getenv("NOTES_DATA_PATH", "notes.json"),
        port=int(os.getenv("PORT", "5001")),
    )
