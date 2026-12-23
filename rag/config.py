"""Central settings. Override any value with an environment variable or .env file."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

# huggingface_hub only reads HF_TOKEN; accept the LangChain-style name too
_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
if _token:
    os.environ["HF_TOKEN"] = _token.strip().strip("\"'")


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes")


@dataclass(frozen=True)
class Settings:
    llm_model: str = os.getenv("LLM_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
    embed_model: str = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    load_in_4bit: bool = _env_bool("LOAD_IN_4BIT", True)

    # Chunking (measured in words). 150 words ≈ 200 tokens, safely under
    # the embedder's 256-token limit so no chunk text is cut off.
    chunk_size: int = 150
    chunk_overlap: int = 30

    # Retrieval
    top_k: int = 5

    # Generation
    max_new_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.8
    history_turns: int = 3  # past Q&A pairs sent to the model for follow-ups


settings = Settings()
