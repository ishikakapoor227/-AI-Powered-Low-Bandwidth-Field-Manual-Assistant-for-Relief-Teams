"""Suggests SIM_THRESHOLD from your real embeddings. Run after `python -m app.ingest`:  python scripts/calibrate_threshold.py"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from app import config
from app.retriever import Retriever
OFF = ["Who won the cricket match yesterday?", "What is the capital of France?", "Write me a poem about love",
       "How do I bake a chocolate cake?", "Tell me a joke", "What is the price of gold today?", "How do I fix my car engine oil leak at home?",
       "Explain quantum computing"]
rt = Retriever(); qa = [q for q in json.loads((ROOT / "eval/qa_pairs.json").read_text()) if q["role"] == "volunteer"]
best = lambda role, q: (rt.search(role, q, threshold=-1, k=1) or [{"score": 0}])[0]["score"]
rel = sorted(best("volunteer", q["question"]) for q in qa); off = sorted(best("volunteer", q) for q in OFF)
print("MODE:", config.mode_label()); print("relevant best scores: min %.2f median %.2f" % (rel[0], rel[len(rel)//2]))
print("off-topic best scores: median %.2f max %.2f" % (off[len(off)//2], off[-1]))
print("Suggested SIM_THRESHOLD = %.2f (put it in .env)" % ((rel[max(0, len(rel)//20)] + off[-1]) / 2))
