"""Central configuration. Everything is read from environment variables (or a .env file)."""
import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_env_file():
    # Tiny .env reader so no extra dependency is needed. Real environment variables win.
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file()

# ---------------------------------------------------------------- Nexus AI
NEXUS_BASE_URL = os.getenv("NEXUS_BASE_URL", "https://nexusapi.navigatelabs.ai/v1")
NEXUS_API_KEY = os.getenv("NEXUS_API_KEY", "")
MOCK = os.getenv("NEXUS_MOCK", "0") == "1"      # offline demo / tests only. Never used silently.
LOCAL = os.getenv("LOCAL_MODE", "0") == "1"     # local models (Ollama + faster-whisper + Piper)

MODELS = {
    "llm": os.getenv("LLM_MODEL", "llama3-8b-instruct" if LOCAL else "gpt-4.1-nano"),
    "vision": os.getenv("VISION_MODEL", "llava:7b" if LOCAL else "gpt-4.1-nano"),
    "embed": os.getenv("EMBED_MODEL", "nomic-embed-text" if LOCAL else "text-embedding-3-small"),
    "stt": os.getenv("STT_MODEL", "base" if LOCAL else "whisper-1"),
    "tts": os.getenv("TTS_MODEL", "en_US-lessac-medium" if LOCAL else "gemini-2.5-flash-tts"),
}
TTS_VOICE = os.getenv("TTS_VOICE", "alloy")
NEXUS_MAX_RPM = int(os.getenv("NEXUS_MAX_RPM", "15"))           # client-side throttle (avoids HTTP 429)
NEXUS_TIMEOUT = int(os.getenv("NEXUS_TIMEOUT", "60"))
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

# ---------------------------------------------------------------- Answer budget (hard limits)
MAX_WORDS = 100          # words in the written answer (steps + numbers + citation ids)
TARGET_WORDS = 90        # what the prompt asks the model to aim for
MAX_STEPS = 8
MAX_AUDIO_SECONDS = 30
SPOKEN_MAX_WORDS = 65    # ~2.5 words/second -> about 26 s
TOP_K = 4
GROUND_MIN = float(os.getenv("GROUND_MIN", "0.5"))   # min share of a step's content words found in its cited chunk
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(3 * 1024 * 1024)))

# Similarity threshold: below this the answer is "Not covered in approved manuals."
# Real embeddings and the offline mock embeddings have different score ranges.
SIM_THRESHOLD = float(os.getenv("SIM_THRESHOLD", "0.18" if MOCK else "0.30"))

# ---------------------------------------------------------------- Paths
DATA_DIR = Path(os.getenv("ASTRAEDGE_DATA_DIR", str(BASE_DIR / "data")))
INDEX_DIR = Path(os.getenv("ASTRAEDGE_INDEX_DIR", str(BASE_DIR / "index")))
AUDIO_DIR = Path(os.getenv("ASTRAEDGE_AUDIO_DIR", str(BASE_DIR / "audio_out")))
DB_PATH = Path(os.getenv("ASTRAEDGE_DB", str(BASE_DIR / "astraedge.db")))

# ---------------------------------------------------------------- Auth
JWT_SECRET = os.getenv("JWT_SECRET") or secrets.token_urlsafe(48)   # random per start if not set
JWT_HOURS = int(os.getenv("JWT_HOURS", "8"))
DEMO_VOLUNTEER_PASSWORD = os.getenv("DEMO_VOLUNTEER_PASSWORD", "volunteer123")
DEMO_TEAMLEAD_PASSWORD = os.getenv("DEMO_TEAMLEAD_PASSWORD", "teamlead123")

ROLE_VOLUNTEER = "volunteer"
ROLE_TEAM_LEAD = "team_lead"


def mode_label():
    if MOCK:
        return "MOCK (offline demo - not real model output)"
    if LOCAL:
        return "LOCAL (Ollama + faster-whisper + Piper)"
    return "LIVE (Nexus AI)"
