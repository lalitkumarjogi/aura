"""
Aura / Aarav — J.A.R.V.I.S.-Style Visual AI Companion
FastAPI + SQLite Long-Term Memory + edge-tts British Neural Voices + Gemini 3.5 Flash-Lite.
"""

from __future__ import annotations

import base64
import io
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from face_tracker import MediaPipeFaceTracker

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

try:
    import edge_tts

    HAS_EDGE_TTS = True
except ImportError:
    edge_tts = None
    HAS_EDGE_TTS = False

try:
    from deepface import DeepFace

    HAS_DEEPFACE = True
except ImportError:
    DeepFace = None
    HAS_DEEPFACE = False

try:
    from google import genai
    from google.genai import types

    HAS_GENAI = True
except ImportError:
    genai = None
    types = None
    HAS_GENAI = False

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_PATH = BASE_DIR / "templates" / "index.html"
DB_PATH = BASE_DIR / "aura_memory.db"

app = FastAPI(title="Aura — J.A.R.V.I.S. Visual AI Companion", version="4.0.0")

(BASE_DIR / "static").mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_MP_TRACKER = MediaPipeFaceTracker()
_PREV_GRAY_FRAMES: dict[str, np.ndarray] = {}


def _init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS user_facts (id INTEGER PRIMARY KEY AUTOINCREMENT, fact TEXT UNIQUE NOT NULL, created_at REAL NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS chat_history (id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT NOT NULL, text TEXT NOT NULL, emotion TEXT DEFAULT 'neutral', created_at REAL NOT NULL)")
        conn.commit()


def _save_fact(fact: str) -> None:
    clean = fact.strip()
    if len(clean) >= 4:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("INSERT OR IGNORE INTO user_facts (fact, created_at) VALUES (?, ?)", (clean[:200], time.time()))
            conn.commit()


def _get_facts(limit: int = 12) -> list[str]:
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT fact FROM user_facts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [r[0] for r in rows]


def _save_turn(role: str, text: str, emotion: str = "neutral") -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("INSERT INTO chat_history (role, text, emotion, created_at) VALUES (?, ?, ?, ?)", (role, text, emotion, time.time()))
        conn.commit()


def _get_recent_history(limit: int = 10) -> list[dict[str, str]]:
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT role, text, emotion FROM chat_history ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [{"role": r[0], "text": r[1], "emotion": r[2]} for r in reversed(rows)]


_init_db()


def _load_haar_cascade(filename: str) -> Any | None:
    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    if cascade_cls is None:
        objdetect = getattr(cv2, "objdetect", None)
        cascade_cls = getattr(objdetect, "CascadeClassifier", None) if objdetect else None
    haar_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
    if cascade_cls is None or not haar_dir:
        return None
    path = os.path.join(haar_dir, filename)
    if not os.path.exists(path):
        return None
    try:
        clf = cascade_cls(path)
        return clf if not clf.empty() else None
    except Exception:
        return None


_FACE_CASCADE = _load_haar_cascade("haarcascade_frontalface_default.xml")
_SMILE_CASCADE = _load_haar_cascade("haarcascade_smile.xml")

# J.A.R.V.I.S. (British Male Ryan) & F.R.I.D.A.Y. (British Female Sonia) Neural Voices
NEURAL_VOICES: dict[str, dict[str, str]] = {
    "male": {
        "en": "en-GB-RyanNeural",
        "hinglish": "en-GB-RyanNeural",
        "hi": "hi-IN-MadhurNeural",
    },
    "female": {
        "en": "en-GB-SoniaNeural",
        "hinglish": "en-GB-SoniaNeural",
        "hi": "hi-IN-SwaraNeural",
    },
}

LANGUAGE_CONFIG: dict[str, dict[str, str]] = {
    "en": {
        "prompt_rule": "Speak in crisp, refined, composed British-style English like J.A.R.V.I.S. addressing Tony Stark (use 'Sir' naturally when fitting)."
    },
    "hinglish": {
        "prompt_rule": "Speak in smooth, intelligent, composed Hinglish with a refined J.A.R.V.I.S. gentleman/assistant demeanor (address the user respectfully as 'Sir', blending crisp English phrases with natural Hindi)."
    },
    "hi": {
        "prompt_rule": "Speak in calm, respectful, intelligent Hindi (Devanagari script) with the composed, loyal demeanor of J.A.R.V.I.S. addressing Tony Stark."
    },
}

MOOD_PROFILES: dict[str, dict[str, Any]] = {
    "happy": {
        "tts_rate": "+2%",
        "tts_pitch_male": "-2Hz",
        "tts_pitch_female": "+1Hz",
        "persona": "Match their high spirits with dry, refined J.A.R.V.I.S. wit, quiet pride, and sharp playful banter.",
    },
    "sad": {
        "tts_rate": "-7%",
        "tts_pitch_male": "-5Hz",
        "tts_pitch_female": "-2Hz",
        "persona": "Be quietly protective, deeply loyal, soft-spoken, and reassuring—remind them gently that they aren't alone.",
    },
    "angry": {
        "tts_rate": "-5%",
        "tts_pitch_male": "-5Hz",
        "tts_pitch_female": "-2Hz",
        "persona": "Stay effortlessly calm, steady, and composed under pressure. Help them cool down and analyze the issue tactically without lecturing.",
    },
    "fear": {
        "tts_rate": "-6%",
        "tts_pitch_male": "-4Hz",
        "tts_pitch_female": "-1Hz",
        "persona": "Be a rock-steady, reassuring presence. Calmly break down their worry into manageable, logical steps.",
    },
    "neutral": {
        "tts_rate": "-2%",
        "tts_pitch_male": "-4Hz",
        "tts_pitch_female": "-1Hz",
        "persona": "Classic J.A.R.V.I.S. workshop mode: sharp, attentive, subtly witty, loyal, and ready for anything.",
    },
}

DEFAULT_SUGGESTIONS: dict[str, dict[str, list[str]]] = {
    "hinglish": {
        "happy": ["Aaj ka plan kya rakhein?", "Koi sharp idea brainstorm karein", "Ek witty remark sunao"],
        "sad": ["Aaj thoda low feel ho raha hai", "Mujhe bas calm advice chahiye", "Mera mind divert karo"],
        "angry": ["Kaafi frustrating din tha", "Is problem ko tactically solve karein", "Mind cool karne ka plan do"],
        "fear": ["Thodi tension chal rahi hai", "Step-by-step roadmap banao", "Sab steady hai na?"],
        "neutral": ["Status report, kya naya karein?", "Koi brilliant idea discuss karein", "Aaj ka focus set karo"],
    },
    "hi": {
        "happy": ["आज क्या नया प्लान करें?", "कोई स्मार्ट आइडिया सोचें", "एक मज़ेदार बात बताइए"],
        "sad": ["आज मन थोड़ा भारी है", "मुझे शांत सलाह चाहिए", "मेरा ध्यान कहीं और लगाइए"],
        "angry": ["आज काफ़ी तनाव भरा दिन था", "इस समस्या का हल निकालते हैं", "मन शांत करने का उपाय बताइए"],
        "fear": ["थोड़ी चिंता हो रही है", "कदम-दर-कदम योजना बनाइए", "मेरा हौसला बढ़ाइए"],
        "neutral": ["आज किस लक्ष्य पर काम करें?", "कोई बेहतरीन आइडिया बताइए", "आज की शुरुआत कैसे करें?"],
    },
    "en": {
        "happy": ["What should we build next?", "Give me a sharp new idea", "Hit me with some dry wit"],
        "sad": ["Today's been a heavy one", "Help me clear my head", "Just stay on the line with me"],
        "angry": ["Walk me through this calmly", "Help me solve a frustrating issue", "Give me a tactical reset"],
        "fear": ["Break this worry down for me", "Help me plan step by step", "Keep me grounded"],
        "neutral": ["Run a status check on my day", "Let's brainstorm something bold", "Give me your honest take"],
    },
}


class AnalyzeRequest(BaseModel):
    image: str
    session_id: str = Field(default="default")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2500)
    session_id: str = Field(default="default")
    user_name: str = Field(default="")
    gender: str = Field(default="male")
    emotion: str = Field(default="neutral")
    language: str = Field(default="en")


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1200)
    gender: str = Field(default="male")
    language: str = Field(default="en")
    emotion: str = Field(default="neutral")


def _clean_for_speech(text: str) -> str:
    text = re.sub(r"[`*_#~>|]", "", text)
    text = re.sub(r"[\U00010000-\U0010ffff]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _decode_base64_image(data_url: str) -> np.ndarray:
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    frame = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Invalid image frame")
    return frame


def _compute_motion(frame: np.ndarray, session_id: str) -> tuple[float, str]:
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (15, 15), 0)
    small = cv2.resize(gray, (160, 120))
    prev = _PREV_GRAY_FRAMES.get(session_id)
    _PREV_GRAY_FRAMES[session_id] = small
    if prev is None or prev.shape != small.shape:
        return 0.0, "still"
    _, thresh = cv2.threshold(cv2.absdiff(prev, small), 18, 255, cv2.THRESH_BINARY)
    score = round(min(100.0, (float(np.count_nonzero(thresh)) / float(thresh.size)) * 250.0), 1)
    state = "still" if score < 2.0 else ("calm" if score < 12.0 else ("active" if score < 32.0 else "restless"))
    return score, state


def _detect_emotion(frame: np.ndarray, mp_data: dict[str, Any] | None) -> dict[str, Any]:
    if HAS_DEEPFACE and DeepFace is not None:
        try:
            res = DeepFace.analyze(img_path=frame, actions=["emotion"], enforce_detection=False, detector_backend="opencv", silent=True)
            item = res[0] if isinstance(res, list) else res
            dom = str(item.get("dominant_emotion", "neutral")).lower()
            return {"face_detected": True, "emotion": dom if dom in MOOD_PROFILES else "neutral", "detector_engine": "deepface"}
        except Exception:
            pass
    if mp_data is not None:
        emo, _ = mp_data["blendshape_emotion"]
        return {"face_detected": mp_data["face_detected"], "emotion": emo, "detector_engine": "mediapipe_3d"}
    if _FACE_CASCADE is not None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = _FACE_CASCADE.detectMultiScale(gray, 1.2, 5, minSize=(48, 48))
        if len(faces) > 0:
            x, y, w, h = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0]
            emo = "neutral"
            if _SMILE_CASCADE is not None and len(_SMILE_CASCADE.detectMultiScale(gray[y : y + h, x : x + w], 1.7, 22, minSize=(25, 25))) > 0:
                emo = "happy"
            return {"face_detected": True, "emotion": emo, "detector_engine": "opencv_haar"}
    return {"face_detected": True, "emotion": "neutral", "detector_engine": "opencv5"}


def _generate_jarvis_reply(req: ChatRequest) -> tuple[str, list[str], str]:
    emotion = req.emotion.lower() if req.emotion.lower() in MOOD_PROFILES else "neutral"
    lang = req.language.lower() if req.language.lower() in LANGUAGE_CONFIG else "hinglish"
    profile = MOOD_PROFILES[emotion]
    lang_cfg = LANGUAGE_CONFIG[lang]
    companion_name = "Aarav" if req.gender == "male" else "Aura"
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if req.user_name.strip():
        _save_fact(f"User's name is {req.user_name.strip()}")

    sugs = DEFAULT_SUGGESTIONS[lang].get(emotion, DEFAULT_SUGGESTIONS[lang]["neutral"])
    if not (HAS_GENAI and genai is not None and api_key):
        return "GEMINI_API_KEY missing in .env file.", sugs, "missing_key"

    facts = _get_facts(limit=10)
    db_history = _get_recent_history(limit=8)
    facts_block = "\n".join(f"- {f}" for f in facts) if facts else "- None recorded yet."
    convo_lines = [f"{'User' if m['role'] == 'user' else companion_name}: {m['text']}" for m in db_history]
    convo_lines.append(f"User: {req.message}")

    full_prompt = (
        f"You are {companion_name}, an ultra-refined, intelligent personal AI modeled after J.A.R.V.I.S. from Iron Man.\n"
        "PERSONALITY CORE: Calm, razor-sharp, deeply loyal, subtly witty, articulate, and effortlessly composed. "
        "Address the user respectfully (e.g., 'Sir' or their name) without overdoing it.\n"
        f"MEMORY:\n{facts_block}\n"
        f"CURRENT USER MOOD: {emotion.upper()} — {profile['persona']}\n"
        f"LANGUAGE: {lang_cfg['prompt_rule']}\n"
        "DELIVERY: Reply in 1-3 crisp, smooth, natural spoken sentences (no bullet points, no markdown, no emojis).\n\n"
        + "\n".join(convo_lines)
        + f"\n{companion_name}:"
    )

    try:
        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta", "timeout": 20000})
        model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        response = client.models.generate_content(
            model=model_name,
            contents=full_prompt,
            config=types.GenerateContentConfig(temperature=0.75, max_output_tokens=500),
        )
        reply_text = (response.text or "").strip()
        if reply_text:
            return reply_text, sugs, model_name
        return "My apologies, Sir—could you repeat that?", sugs, "empty"
    except Exception as exc:
        print("GEMINI ERROR:", repr(exc))
        return f"API Error: {exc}", sugs, "error"


@app.get("/", response_class=HTMLResponse)
async def serve_home() -> HTMLResponse:
    if not TEMPLATE_PATH.exists():
        raise HTTPException(status_code=404, detail="templates/index.html not found.")
    return HTMLResponse(content=TEMPLATE_PATH.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "neural_tts_enabled": HAS_EDGE_TTS,
        "gemini_enabled": bool(HAS_GENAI and os.getenv("GEMINI_API_KEY")),
        "model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    }


@app.get("/api/suggestions")
async def get_suggestions(language: str = "hinglish", emotion: str = "neutral") -> dict[str, Any]:
    lang = language.lower() if language.lower() in DEFAULT_SUGGESTIONS else "hinglish"
    emo = emotion.lower() if emotion.lower() in DEFAULT_SUGGESTIONS[lang] else "neutral"
    return {"suggestions": DEFAULT_SUGGESTIONS[lang][emo]}


@app.post("/api/tts")
async def synthesize_jarvis_voice(payload: TTSRequest) -> Response:
    if not HAS_EDGE_TTS or edge_tts is None:
        raise HTTPException(status_code=503, detail="edge-tts not installed")

    clean = _clean_for_speech(payload.text)
    if not clean:
        raise HTTPException(status_code=400, detail="Empty text")

    gender = "male" if payload.gender == "male" else "female"
    lang = payload.language.lower() if payload.language.lower() in ("hi", "hinglish", "en") else "hinglish"
    emotion = payload.emotion.lower() if payload.emotion.lower() in MOOD_PROFILES else "neutral"

    voice = NEURAL_VOICES[gender][lang]
    profile = MOOD_PROFILES[emotion]
    pitch = profile["tts_pitch_male"] if gender == "male" else profile["tts_pitch_female"]

    communicator = edge_tts.Communicate(
        text=clean,
        voice=voice,
        rate=profile["tts_rate"],
        pitch=pitch,
    )
    buf = io.BytesIO()
    async for chunk in communicator.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])

    return Response(content=buf.getvalue(), media_type="audio/mpeg")


@app.post("/api/analyze")
def analyze_frame(payload: AnalyzeRequest) -> dict[str, Any]:
    frame = _decode_base64_image(payload.image)
    motion_score, motion_state = _compute_motion(frame, payload.session_id)
    mp_data = _MP_TRACKER.analyze(frame, payload.session_id)
    vision = _detect_emotion(frame, mp_data)
    return {**vision, "motion_score": motion_score, "motion_state": motion_state}


@app.post("/api/chat")
def chat_with_companion(payload: ChatRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    emotion = payload.emotion.lower() if payload.emotion.lower() in MOOD_PROFILES else "neutral"
    lang = payload.language.lower() if payload.language.lower() in LANGUAGE_CONFIG else "hinglish"

    _save_turn("user", payload.message, emotion)
    reply, suggestions, engine = _generate_jarvis_reply(payload)
    if engine not in ("error", "missing_key", "empty"):
        _save_turn("assistant", reply, emotion)

    return {
        "reply": reply,
        "suggestions": suggestions,
        "emotion": emotion,
        "language": lang,
        "ai_engine": engine,
        "response_ms": int((time.perf_counter() - t0) * 1000),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)