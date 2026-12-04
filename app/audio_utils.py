"""Small audio helpers (standard library only).

TTS services return different formats (WAV, MP3 or raw PCM). We normalise to a playable file and
MEASURE the real duration, because the answer must stay under 30 seconds of audio.
"""
import io
import wave

WORDS_PER_SECOND = 2.5          # used only as a fallback estimate

_MP3_BITRATES_V1_L3 = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0]
_MP3_BITRATES_V2_L3 = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0]


def estimate_duration(text):
    return len(text.split()) / WORDS_PER_SECOND


def pcm_to_wav(pcm, rate=24000, channels=1, width=2):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def wav_duration(data):
    with wave.open(io.BytesIO(data), "rb") as w:
        frames, rate = w.getnframes(), w.getframerate()
    return frames / float(rate) if rate else 0.0


def sniff(data):
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav"
    if data[:3] == b"ID3" or (len(data) > 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return "mp3"
    if data[:4] == b"OggS":
        return "ogg"
    return "unknown"


def mp3_duration(data):
    # Constant-bitrate estimate from the first frame header (good enough for a limit check).
    start = 0
    if data[:3] == b"ID3" and len(data) > 10:
        size = (data[6] & 0x7F) << 21 | (data[7] & 0x7F) << 14 | (data[8] & 0x7F) << 7 | (data[9] & 0x7F)
        start = 10 + size
    for i in range(start, min(len(data) - 4, start + 4096)):
        if data[i] == 0xFF and (data[i + 1] & 0xE0) == 0xE0:
            version = (data[i + 1] >> 3) & 0x03          # 3 = MPEG1, 2 = MPEG2, 0 = MPEG2.5
            layer = (data[i + 1] >> 1) & 0x03            # 1 = layer III
            idx = (data[i + 2] >> 4) & 0x0F
            if layer != 1 or version == 1 or idx in (0, 15):
                continue
            table = _MP3_BITRATES_V1_L3 if version == 3 else _MP3_BITRATES_V2_L3
            bitrate = table[idx] * 1000
            if bitrate:
                return (len(data) - start) * 8.0 / bitrate
    return None


def normalize_audio(data, content_type=""):
    """Returns {"bytes", "ext", "duration", "measured"}.  measured=False means the duration is an estimate."""
    kind = sniff(data)
    ctype = (content_type or "").lower()
    if kind == "wav":
        try:
            return {"bytes": data, "ext": "wav", "duration": wav_duration(data), "measured": True}
        except Exception:
            pass
    if kind == "mp3":
        dur = mp3_duration(data)
        return {"bytes": data, "ext": "mp3", "duration": dur if dur is not None else 0.0, "measured": dur is not None}
    if kind == "ogg":
        return {"bytes": data, "ext": "ogg", "duration": 0.0, "measured": False}
    # Unknown: assume raw 16-bit mono PCM at 24 kHz (what Gemini-style TTS returns) and wrap it as WAV.
    if "pcm" in ctype or "octet" in ctype or kind == "unknown":
        wav = pcm_to_wav(data)
        return {"bytes": wav, "ext": "wav", "duration": wav_duration(wav), "measured": True}
    return {"bytes": data, "ext": "bin", "duration": 0.0, "measured": False}
