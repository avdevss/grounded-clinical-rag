import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "qwen2.5:7b")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")

CORPUS_DIR = Path(os.environ.get("CORPUS_DIR", ROOT / "corpus"))
EMBED_CACHE = ROOT / ".cache" / "embeddings.json"

LLM_TIMEOUT_S = 180
LLM_MAX_RETRIES = 2
TOOL_TIMEOUT_S = 2.0
MAX_TOOL_ROUNDS = 3
MAX_REPAIR_ATTEMPTS = 2

CHUNK_MAX_WORDS = 180
CHUNK_STRIDE_WORDS = 120

TOP_K = 4
MIN_SIMILARITY = 0.50
CONFIDENCE_THRESHOLD = 0.60

FAULT_INJECT = os.environ.get("FAULT_INJECT", "")
