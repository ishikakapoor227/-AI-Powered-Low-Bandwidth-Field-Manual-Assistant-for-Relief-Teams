"""Step 1 of the build order: check that every Nexus capability works with YOUR key.
Run:  python scripts/verify_models.py"""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config, audio_utils
from app.nexus_client import get_client, NexusError

client = get_client(); rows = []
def step(name, fn):
    try: rows.append((name, "PASS", str(fn())[:70]))
    except Exception as e: rows.append((name, "FAIL", str(e)[:70]))

print("MODE:", config.mode_label(), "| models:", client.models)
step("list models", lambda: str(len(client.list_models())) + " models listed")
step("chat (LLM)", lambda: client.chat([{"role": "user", "content": "Reply with the word OK"}], max_tokens=10)[0])
step("embeddings", lambda: "dim=%d" % len(client.embed(["generator oil level"])[0]))
def vision():
    from scripts_helper import nameplate_bytes
    return client.describe_image(nameplate_bytes(), "Read this plate. Reply with the model number only.", mime="image/png")[0]
step("vision (photo OCR)", vision)
def tts_stt():
    raw = client.tts("Check the oil level before starting the generator.")
    norm = audio_utils.normalize_audio(raw["bytes"], raw.get("content_type", ""))
    heard = client.transcribe(norm["bytes"], filename="t." + norm["ext"], mime="audio/" + norm["ext"])
    return "TTS %.1fs (%s) -> STT heard: %s" % (norm["duration"], "measured" if norm["measured"] else "estimated", heard)
step("TTS then STT round trip", tts_stt)
print("\n%-26s %-5s %s" % ("CHECK", "RESULT", "DETAIL"))
for r in rows: print("%-26s %-6s %s" % r)
sys.exit(0 if all(r[1] == "PASS" for r in rows) else 1)
