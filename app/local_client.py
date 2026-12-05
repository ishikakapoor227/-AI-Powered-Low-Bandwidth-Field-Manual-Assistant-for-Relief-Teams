"""Local/free model client (Ollama, faster-whisper, Piper) — drop-in replacement for NexusClient."""
import base64
import collections
import json
import threading
import time
import subprocess
import tempfile
import os
from pathlib import Path
from typing import Optional, List, Dict, Any

import requests
import numpy as np

from . import config


class LocalError(Exception):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def estimate_tokens(text):
    return max(1, len(text) // 4)


class LocalClient:
    """Local models via Ollama + faster-whisper + Piper."""

    def __init__(self, ollama_url=None, models=None, max_rpm=60, timeout=120):
        self.ollama_url = (ollama_url or config.OLLAMA_URL).rstrip("/")
        self.models = dict(models or config.MODELS)
        self.max_rpm = max_rpm
        self.timeout = timeout
        self._calls = collections.deque()
        self._lock = threading.Lock()
        self._piper_voice = None

    def _wait_for_slot(self):
        with self._lock:
            now = time.time()
            while self._calls and now - self._calls[0] > 60:
                self._calls.popleft()
            if len(self._calls) >= self.max_rpm:
                time.sleep(max(0.0, 60 - (now - self._calls[0])) + 0.2)
            self._calls.append(time.time())

    def _ollama_request(self, path, method="POST", json_body=None, retries=2):
        url = self.ollama_url + path
        last = "unknown error"
        for attempt in range(retries + 1):
            self._wait_for_slot()
            try:
                r = requests.request(method, url, json=json_body, timeout=self.timeout)
            except requests.exceptions.Timeout:
                last = "timeout"
                continue
            except requests.exceptions.RequestException as e:
                raise LocalError(f"network error ({type(e).__name__})")
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(2 * (attempt + 1))
                last = f"HTTP {r.status_code}"
                continue
            raise LocalError(f"HTTP {r.status_code} on {path}: {r.text}", status=r.status_code)
        raise LocalError(f"{last} on {path} after {retries + 1} attempts")

    def chat(self, messages, model=None, max_tokens=350, temperature=0.0, json_mode=False):
        model_name = model or self.models["llm"]
        body = {
            "model": model_name,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens}
        }
        if json_mode:
            body["format"] = "json"
        r = self._ollama_request("/api/chat", json_body=body)
        try:
            data = r.json()
            text = data.get("message", {}).get("content", "") or ""
        except (ValueError, KeyError):
            raise LocalError("unexpected chat response format")
        usage = data.get("usage", {})
        tin = usage.get("prompt_tokens", estimate_tokens(json.dumps(messages)))
        tout = usage.get("completion_tokens", estimate_tokens(text))
        return text.strip(), {"tokens_in": int(tin), "tokens_out": int(tout), "estimated": True}

    def embed(self, texts, model=None):
        model_name = model or self.models["embed"]
        vectors = []
        for i in range(0, len(texts), 32):
            batch = texts[i:i + 32]
            r = self._ollama_request("/api/embed", json_body={"model": model_name, "input": batch})
            try:
                vecs = r.json().get("embeddings", [])
                vectors.extend(vecs)
            except (ValueError, KeyError):
                raise LocalError("unexpected embeddings response format")
        if len(vectors) != len(texts):
            raise LocalError("embeddings count mismatch")
        return vectors

    def transcribe(self, audio_bytes, filename="audio.webm", mime="audio/webm", language=None, model=None):
        with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as f:
            f.write(audio_bytes)
            tmp_path = f.name
        try:
            cmd = ["faster-whisper", "--model", model or self.models["stt"], "--output_format", "json", tmp_path]
            if language:
                cmd.extend(["--language", language])
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
            if result.returncode != 0:
                raise LocalError(f"faster-whisper failed: {result.stderr}")
            data = json.loads(result.stdout)
            return data.get("text", "").strip()
        finally:
            try:
                os.unlink(tmp_path)
            except:
                pass

    def describe_image(self, image_bytes, prompt, mime="image/jpeg", model=None, max_tokens=250):
        model_name = model or self.models["vision"]
        data_url = "data:%s;base64,%s" % (mime, base64.b64encode(image_bytes).decode("ascii"))
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]
        }]
        return self.chat(messages, model=model_name, max_tokens=max_tokens)

    def tts(self, text, voice=None, model=None):
        voice_name = voice or config.TTS_VOICE
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_path = f.name
        try:
            tts_model = model or self.models["tts"]
            cmd = ["piper", "--model", tts_model, "--output_file", tmp_path, "--sentence_silence", "0.3"]
            proc = subprocess.run(cmd, input=text, capture_output=True, text=True, timeout=self.timeout)
            if proc.returncode != 0:
                raise LocalError(f"piper failed: {proc.stderr}")
            with open(tmp_path, "rb") as af:
                audio_bytes = af.read()
            return {"bytes": audio_bytes, "content_type": "audio/wav"}
        finally:
            try:
                os.unlink(tmp_path)
            except:
                pass

    def list_models(self):
        r = self._ollama_request("/api/tags", method="GET")
        try:
            return sorted(m["name"] for m in r.json().get("models", []))
        except (ValueError, KeyError):
            raise LocalError("unexpected models response format")


_local_client = None


def get_local_client():
    global _local_client
    if _local_client is not None:
        return _local_client
    _local_client = LocalClient()
    return _local_client