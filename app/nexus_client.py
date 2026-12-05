"""ONE adapter for every Nexus AI call (chat, embeddings, speech-to-text, vision, text-to-speech).

All inference in this project goes through this file, using the OpenAI-compatible Nexus endpoint.
Nothing here ever prints or logs the API key.
"""
import base64
import collections
import json
import re
import threading
import time

import requests

from . import config


class NexusError(Exception):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def _redact(text):
    # Keep error text short and remove key identifiers / bearer tokens.
    t = re.sub(r"api_key:\s*\S+", "api_key: [hidden]", str(text))
    t = re.sub(r"Bearer\s+\S+", "Bearer [hidden]", t)
    return t.replace("\n", " ")[:200]


def estimate_tokens(text):
    return max(1, len(text) // 4)


class NexusClient:
    mock = False

    def __init__(self, base_url=None, api_key=None, models=None, max_rpm=None, timeout=None):
        self.base_url = (base_url or config.NEXUS_BASE_URL).rstrip("/")
        self.api_key = api_key or config.NEXUS_API_KEY
        self.models = dict(models or config.MODELS)
        self.max_rpm = max_rpm or config.NEXUS_MAX_RPM
        self.timeout = timeout or config.NEXUS_TIMEOUT
        self._calls = collections.deque()
        self._lock = threading.Lock()
        self._json_mode_ok = True
        self._use_max_completion_tokens = False
        self._tts_voice = None

    # ------------------------------------------------------------ transport
    def _wait_for_slot(self):
        # Sliding-window throttle so we stay below the gateway's requests-per-minute limit.
        with self._lock:
            now = time.time()
            while self._calls and now - self._calls[0] > 60:
                self._calls.popleft()
            if len(self._calls) >= self.max_rpm:
                time.sleep(max(0.0, 60 - (now - self._calls[0])) + 0.2)
            self._calls.append(time.time())

    def _request(self, path, method="POST", json_body=None, files=None, data=None, retries=3, timeout=None):
        url = self.base_url + path
        headers = {"Authorization": "Bearer " + self.api_key}
        last = "unknown error"
        for attempt in range(retries + 1):
            self._wait_for_slot()
            try:
                r = requests.request(method, url, headers=headers, json=json_body, files=files, data=data,
                                     timeout=timeout or self.timeout)
            except requests.exceptions.Timeout:
                last = "timeout"
                continue
            except requests.exceptions.RequestException as e:
                raise NexusError("network error (" + type(e).__name__ + ")")
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                retry_after = (r.headers or {}).get("Retry-After", "")
                if str(retry_after).strip().isdigit():
                    wait = min(float(retry_after), 60)
                else:
                    wait = 8 * (attempt + 1) if r.status_code == 429 else 2 * (attempt + 1)
                last = "HTTP " + str(r.status_code)
                time.sleep(wait)
                continue
            raise NexusError("HTTP %s on %s: %s" % (r.status_code, path, _redact(r.text)), status=r.status_code)
        raise NexusError("%s on %s after %d attempts" % (last, path, retries + 1))

    # ------------------------------------------------------------ chat
    def chat(self, messages, model=None, max_tokens=350, temperature=0.0, json_mode=False):
        """Returns (text, usage) where usage = {"tokens_in", "tokens_out", "estimated"}."""
        body = {"model": model or self.models["llm"], "messages": messages, "temperature": temperature}
        body["max_completion_tokens" if self._use_max_completion_tokens else "max_tokens"] = max_tokens
        if json_mode and self._json_mode_ok:
            body["response_format"] = {"type": "json_object"}
        try:
            r = self._request("/chat/completions", json_body=body)
        except NexusError as e:
            msg = str(e)
            if e.status in (400, 422) and "response_format" in body and "response_format" in msg:
                self._json_mode_ok = False                       # this model does not support JSON mode
                body.pop("response_format")
                r = self._request("/chat/completions", json_body=body)
            elif e.status in (400, 422) and "max_completion_tokens" in msg and not self._use_max_completion_tokens:
                self._use_max_completion_tokens = True
                body["max_completion_tokens"] = body.pop("max_tokens")
                r = self._request("/chat/completions", json_body=body)
            else:
                raise
        try:
            data = r.json()
            text = data["choices"][0]["message"]["content"] or ""
        except (ValueError, KeyError, IndexError, TypeError):
            raise NexusError("unexpected chat response format")
        usage = data.get("usage") or {}
        tin, tout = usage.get("prompt_tokens"), usage.get("completion_tokens")
        estimated = tin is None or tout is None
        if estimated:
            tin, tout = estimate_tokens(json.dumps(messages)), estimate_tokens(text)
        return text.strip(), {"tokens_in": int(tin), "tokens_out": int(tout), "estimated": estimated}

    # ------------------------------------------------------------ embeddings
    def embed(self, texts, model=None):
        vectors = []
        for i in range(0, len(texts), 64):
            batch = texts[i:i + 64]
            r = self._request("/embeddings", json_body={"model": model or self.models["embed"], "input": batch})
            try:
                items = sorted(r.json()["data"], key=lambda d: d.get("index", 0))
                vectors.extend([d["embedding"] for d in items])
            except (ValueError, KeyError, TypeError):
                raise NexusError("unexpected embeddings response format")
        if len(vectors) != len(texts):
            raise NexusError("embeddings count mismatch")
        return vectors

    # ------------------------------------------------------------ speech to text
    def transcribe(self, audio_bytes, filename="audio.webm", mime="audio/webm", language=None, model=None):
        data = {"model": model or self.models["stt"], "response_format": "json"}
        if language:
            data["language"] = language
        r = self._request("/audio/transcriptions", files={"file": (filename, audio_bytes, mime)}, data=data)
        try:
            return (r.json().get("text") or "").strip()
        except ValueError:
            raise NexusError("unexpected transcription response format")

    # ------------------------------------------------------------ vision
    def describe_image(self, image_bytes, prompt, mime="image/jpeg", model=None, max_tokens=250):
        """Returns (text, usage). The model is asked to answer with JSON only (see pipeline.py)."""
        data_url = "data:%s;base64,%s" % (mime, base64.b64encode(image_bytes).decode("ascii"))
        messages = [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]}]
        return self.chat(messages, model=model or self.models["vision"], max_tokens=max_tokens)

    # ------------------------------------------------------------ text to speech
    def tts(self, text, voice=None, model=None):
        """Returns {"bytes", "content_type"}. Tries WAV first, then the service default, then fallback voices."""
        voices = [v for v in [self._tts_voice, voice or config.TTS_VOICE, "alloy", "Kore"] if v]
        seen, last_error = set(), None
        for v in voices:
            if v in seen:
                continue
            seen.add(v)
            for fmt in ("wav", None):
                body = {"model": model or self.models["tts"], "input": text, "voice": v}
                if fmt:
                    body["response_format"] = fmt
                try:
                    r = self._request("/audio/speech", json_body=body, retries=1)
                except NexusError as e:
                    last_error = e
                    if e.status in (400, 404, 422):
                        continue                      # try the next format / voice
                    raise
                if not r.content:
                    last_error = NexusError("empty audio response")
                    continue
                self._tts_voice = v
                return {"bytes": r.content, "content_type": r.headers.get("Content-Type", "")}
        raise last_error or NexusError("text-to-speech failed")

    # ------------------------------------------------------------ misc
    def list_models(self):
        r = self._request("/models", method="GET", retries=1)
        try:
            return sorted(m["id"] for m in r.json()["data"])
        except (ValueError, KeyError, TypeError):
            raise NexusError("unexpected models response format")


# ---------------------------------------------------------------- factory
_client = None


def get_client():
    """The shared client. Modes: NEXUS_MOCK=1, LOCAL_MODE=1, or Nexus API (default)."""
    global _client
    if _client is not None:
        return _client
    if config.MOCK:
        from .mock_nexus import MockNexus
        _client = MockNexus()
    elif config.LOCAL:
        from .local_client import get_local_client
        _client = get_local_client()
    else:
        if not config.NEXUS_API_KEY:
            raise NexusError("NEXUS_API_KEY is not set. Put it in a .env file (see .env.example), "
                             "or set NEXUS_MOCK=1 or LOCAL_MODE=1 for offline demo.")
        _client = NexusClient()
    return _client


def set_client(client):
    # Used by tests to inject a fake client.
    global _client
    _client = client
