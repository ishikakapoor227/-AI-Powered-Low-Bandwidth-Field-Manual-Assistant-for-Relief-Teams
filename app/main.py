"""FastAPI app. Thin web layer: auth, uploads, and role handling. All logic lives in pipeline.py.

IMPORTANT: the user's role is loaded from the DATABASE using the username in the JWT.
The request body has no role field and message text is never parsed for role claims.
"""
import re
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import auth, config, db, ingest, logger, pipeline
from .nexus_client import NexusError, get_client

WEB_DIR = config.BASE_DIR / "web"


@asynccontextmanager
async def lifespan(app):
    db.init_db()
    db.seed_users()
    try:
        get_client()          # fails early with a clear message if NEXUS_API_KEY is missing
        ingest.ensure_index()
    except NexusError as e:
        print("STARTUP WARNING:", e)
    print("ASTRAEDGE mode:", config.mode_label())
    yield


app = FastAPI(title="ASTRAEDGE", version="1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://web-rho-seven-6ht13xx708.vercel.app", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------- auth dependencies
def current_user(authorization: str = Header(default="")):
    if not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        username = auth.decode_token(authorization[7:].strip())
    except auth.AuthError:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    user = db.get_user(username)          # role comes from the DB, not from the token or the request
    if not user:
        raise HTTPException(status_code=401, detail="Unknown user")
    return {"username": user["username"], "role": user["role"]}


def team_lead_only(user=Depends(current_user)):
    if user["role"] != config.ROLE_TEAM_LEAD:
        raise HTTPException(status_code=403, detail="Team Lead only")
    return user


# ---------------------------------------------------------------- routes
class LoginBody(BaseModel):
    username: str
    password: str


@app.get("/health")
def health():
    return {"ok": True, "mode": config.mode_label()}


@app.post("/api/login")
def login(body: LoginBody):
    user = db.get_user(body.username.strip())
    if not user or not auth.verify_password(body.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Wrong username or password")
    return {"token": auth.create_token(user["username"], user["role"]), "username": user["username"],
            "role": user["role"]}


@app.get("/api/me")
def me(user=Depends(current_user)):
    return user


def _read_upload(upload: UploadFile, what: str):
    data = upload.file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="%s is too large" % what)
    return data


@app.post("/api/ask")
def ask(text: str = Form(default=""), lang: str = Form(default="en"),
        audio: Optional[UploadFile] = File(default=None), image: Optional[UploadFile] = File(default=None),
        user=Depends(current_user)):
    audio_arg = image_arg = None
    if audio is not None and audio.filename:
        audio_arg = (_read_upload(audio, "Audio"), audio.filename, audio.content_type or "audio/webm")
    if image is not None and image.filename:
        image_arg = (_read_upload(image, "Image"), image.content_type or "image/jpeg")
    try:
        return pipeline.handle_ask(user, text=text, audio=audio_arg, image=image_arg, lang=lang)
    except NexusError as e:
        raise HTTPException(status_code=503, detail="AI service unavailable: %s" % str(e)[:120])


@app.get("/api/citation/{chunk_id}")
def citation(chunk_id: str, user=Depends(current_user)):
    chunk = pipeline.get_retriever().get_chunk(user["role"], chunk_id)
    if not chunk:                              # same answer for "missing" and "not allowed"
        raise HTTPException(status_code=404, detail="Citation not found")
    return {k: chunk[k] for k in ("chunk_id", "doc", "page", "section", "text")}


@app.get("/api/audio/{name}")
def audio_file(name: str, user=Depends(current_user)):
    if not re.fullmatch(r"[a-f0-9]{32}\.(wav|mp3|ogg)", name):
        raise HTTPException(status_code=404, detail="Not found")
    path = config.AUDIO_DIR / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Not found")
    media = {"wav": "audio/wav", "mp3": "audio/mpeg", "ogg": "audio/ogg"}[name.rsplit(".", 1)[1]]
    return FileResponse(str(path), media_type=media)


@app.get("/api/logs")
def logs(limit: int = Query(default=100, ge=1, le=500), mask: bool = Query(default=False),
         user=Depends(team_lead_only)):
    return {"logs": logger.view_logs(limit, mask)}


# ---------------------------------------------------------------- frontend
@app.get("/")
def index():
    return FileResponse(str(WEB_DIR / "index.html"))


app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
