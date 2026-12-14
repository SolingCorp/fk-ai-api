import asyncio
import io
import json
import os
import re
import wave
from typing import AsyncGenerator, Optional

import docx
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()

app = FastAPI(title="Health AI Chat Service")

# Setup CORS for the React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

gemini_client = genai.Client()
LARAVEL_API_URL = os.getenv("LARAVEL_API_URL", "http://localhost:8000/api")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
GEMINI_TRANSCRIBE_MODEL = os.getenv("GEMINI_TRANSCRIBE_MODEL", GEMINI_MODEL)
GEMINI_TTS_MODEL = os.getenv("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")
GEMINI_TTS_VOICE = os.getenv("GEMINI_TTS_VOICE", "Kore")

MAX_VOICE_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_TTS_CHARS = 4000

STATUS_LINE_RE = re.compile(
    r"^\*\((?:Fetching [^)]+|Processing [^)]+)\)\*\s*$",
    re.MULTILINE,
)

MIME_EXTENSION_MAP = {
    "audio/webm": "webm",
    "video/webm": "webm",
    "audio/mp4": "m4a",
    "video/mp4": "mp4",
    "audio/m4a": "m4a",
    "audio/x-m4a": "m4a",
    "audio/ogg": "ogg",
    "audio/opus": "ogg",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/aac": "aac",
}


class ChatRequest(BaseModel):
    conversation_id: Optional[int] = None
    message: str


class SharedChatRequest(BaseModel):
    access_key: str
    conversation_id: Optional[int] = None
    message: str


class TtsRequest(BaseModel):
    text: str
    voice: Optional[str] = None


# ---------------------------------------------------------------------------
# Auth & audio helpers
# ---------------------------------------------------------------------------

def extract_bearer_token(request: Request) -> str:
    auth_header = request.headers.get("Authorization")
    if not auth_header:
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    token = auth_header.replace("Bearer ", "").strip()
    if not token:
        raise HTTPException(status_code=401, detail="Missing Authorization token")
    return token


def build_laravel_headers(user_token: str, include_json_content_type: bool = True) -> dict:
    headers = {
        "Authorization": f"Bearer {user_token}",
        "Accept": "application/json",
    }
    if include_json_content_type:
        headers["Content-Type"] = "application/json"
    return headers


def normalize_audio_upload(raw_mime: Optional[str], filename: Optional[str]) -> tuple[str, str]:
    """Normalize browser MIME strings (e.g. 'audio/webm;codecs=opus') and ensure a clean filename."""
    base_mime = (raw_mime or "audio/webm").split(";")[0].strip().lower()
    if base_mime == "video/webm":
        base_mime = "audio/webm"
    elif base_mime == "audio/x-m4a":
        base_mime = "audio/mp4"

    ext = MIME_EXTENSION_MAP.get(base_mime)
    if not ext and filename and "." in filename:
        ext = filename.rsplit(".", 1)[-1].lower()
    if not ext:
        ext = "webm"

    safe_name = f"voice-note.{ext}"
    return base_mime, safe_name


def clean_text_for_tts(text: str) -> str:
    """Strip inline tool-status markers and Markdown formatting so TTS sounds natural."""
    cleaned = STATUS_LINE_RE.sub("", text)
    # Convert markdown links [label](url) -> label
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    # Remove code fences / inline backticks
    cleaned = re.sub(r"```[\s\S]*?```", " ", cleaned)
    cleaned = cleaned.replace("`", "")
    # Remove markdown headings, bold/italic markers, blockquotes, list bullets
    cleaned = re.sub(r"^\s{0,3}#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*[-*+]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*>\s?", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"(\*\*|__|\*|_)", "", cleaned)
    cleaned = re.sub(r"\n{2,}", ". ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def pcm_to_wav(pcm_bytes: bytes, mime_type: str) -> bytes:
    """Wrap raw linear PCM bytes returned by Gemini TTS into a playable WAV container."""
    sample_rate = 24000
    rate_match = re.search(r"rate=(\d+)", mime_type)
    if rate_match:
        sample_rate = int(rate_match.group(1))

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit signed PCM
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Laravel helper functions — all with explicit timeouts so a slow/dead
# Laravel process never hangs a uvicorn worker indefinitely.
# ---------------------------------------------------------------------------

async def fetch_health_data(user_token: str) -> dict:
    """Fetch personal health records from Laravel."""
    headers = build_laravel_headers(user_token)
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            response = await client.get(f"{LARAVEL_API_URL}/user/health", headers=headers)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            return {"error": f"Failed to fetch health data: {str(e)}"}


async def fetch_profile_data(user_token: str) -> dict:
    """Fetch user profile data from Laravel."""
    headers = build_laravel_headers(user_token)
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            response = await client.get(f"{LARAVEL_API_URL}/user/profile", headers=headers)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            return {"error": f"Failed to fetch profile data: {str(e)}"}


async def fetch_shared_health_data(user_token: str, access_key: str) -> dict:
    """Fetch shared patient health records for an access key from Laravel."""
    headers = build_laravel_headers(user_token)
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            response = await client.get(
                f"{LARAVEL_API_URL}/record_access/view/{access_key}/ai/health-data",
                headers=headers,
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            if e.response.status_code in (402, 403):
                return {"error": "Access to this user's records has been revoked or expired."}
            return {"error": f"Failed to fetch shared health data: {e.response.text}"}
        except Exception as e:
            return {"error": f"Failed to fetch shared health data: {str(e)}"}


async def fetch_chat_context(
    context_url: str,
    user_token: str,
    conversation_id: Optional[int],
    default_error_message: str,
) -> tuple[int, list]:
    """Fetch or create a conversation and its prior messages from Laravel."""
    headers = build_laravel_headers(user_token)
    payload = {"conversation_id": conversation_id} if conversation_id else {}

    async with httpx.AsyncClient(timeout=30.0) as client:
        context_res = await client.get(context_url, headers=headers, params=payload)

    if context_res.status_code != 200:
        error_message = default_error_message
        try:
            error_data = context_res.json()
            if isinstance(error_data, dict) and "message" in error_data:
                error_message = error_data["message"]
            elif context_res.status_code >= 500:
                error_message = "Internal server error from backend service."
        except Exception:
            if context_res.status_code >= 500:
                error_message = "Internal server error from backend service."

        raise HTTPException(status_code=context_res.status_code, detail=error_message)

    context_data = context_res.json()
    return context_data.get("conversation_id"), context_data.get("messages", [])


async def save_chat_interaction(
    save_url: str,
    user_token: str,
    conversation_id: int,
    user_message: str,
    assistant_message: str,
    message_type: str = "text",
    audio_bytes: Optional[bytes] = None,
    audio_filename: Optional[str] = None,
    audio_mime_type: Optional[str] = None,
    audio_duration: Optional[int] = None,
) -> None:
    """Persist a user/assistant interaction (and optional voice note file) to Laravel."""
    async with httpx.AsyncClient(timeout=30.0) as save_client:
        if audio_bytes is not None:
            headers = build_laravel_headers(user_token, include_json_content_type=False)
            form_data = {
                "conversation_id": str(conversation_id),
                "user_message": user_message,
                "assistant_message": assistant_message,
                "message_type": message_type,
            }
            if audio_duration is not None:
                form_data["audio_duration"] = str(audio_duration)

            files = {
                "audio_file": (
                    audio_filename or "voice-note.webm",
                    audio_bytes,
                    audio_mime_type or "audio/webm",
                )
            }
            await save_client.post(save_url, headers=headers, data=form_data, files=files)
        else:
            headers = build_laravel_headers(user_token, include_json_content_type=True)
            await save_client.post(
                save_url,
                headers=headers,
                json={
                    "conversation_id": conversation_id,
                    "user_message": user_message,
                    "assistant_message": assistant_message,
                    "message_type": message_type,
                },
            )


# ---------------------------------------------------------------------------
# Gemini helpers (streaming, transcription, TTS, record attachments)
# ---------------------------------------------------------------------------

async def gemini_stream_chunks(
    contents_snapshot: list,
    config: types.GenerateContentConfig,
) -> AsyncGenerator:
    """
    Async generator that wraps the blocking Gemini SDK stream.
    The event loop stays free to serve other requests while Gemini chunks arrive.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def _iterate():
        try:
            response = gemini_client.models.generate_content_stream(
                model=GEMINI_MODEL,
                contents=contents_snapshot,
                config=config,
            )
            for chunk in response:
                loop.call_soon_threadsafe(queue.put_nowait, ("chunk", chunk))
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

    loop.run_in_executor(None, _iterate)

    while True:
        kind, data = await queue.get()
        if kind == "done":
            return
        if kind == "error":
            raise data
        yield data


async def transcribe_audio(audio_bytes: bytes, mime_type: str) -> str:
    """Transcribe a user voice note into text for conversation history and UI display."""
    def _run() -> str:
        response = gemini_client.models.generate_content(
            model=GEMINI_TRANSCRIBE_MODEL,
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                (
                    "Transcribe this spoken audio verbatim in its original language. "
                    "Return only the transcript text with no extra commentary."
                ),
            ],
            config=types.GenerateContentConfig(temperature=0.0),
        )
        return (response.text or "").strip()

    try:
        transcript = await asyncio.wait_for(asyncio.to_thread(_run), timeout=15.0)
        return transcript or "[Voice Note]"
    except Exception as e:
        print(f"Voice transcription failed: {e}")
        return "[Voice Note]"


async def synthesize_speech(text: str, voice_name: str) -> tuple[bytes, str]:
    """Generate spoken WAV audio from clean text using Gemini TTS."""
    def _run() -> tuple[bytes, str]:
        response = gemini_client.models.generate_content(
            model=GEMINI_TTS_MODEL,
            contents=text,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=voice_name
                        )
                    )
                ),
            ),
        )
        for candidate in response.candidates or []:
            if not candidate.content or not candidate.content.parts:
                continue
            for part in candidate.content.parts:
                if part.inline_data and part.inline_data.data:
                    raw_data = part.inline_data.data
                    mime_type = (part.inline_data.mime_type or "audio/L16;rate=24000").lower()
                    if "pcm" in mime_type or "l16" in mime_type:
                        return pcm_to_wav(raw_data, mime_type), "audio/wav"
                    return raw_data, mime_type
        raise RuntimeError("Gemini TTS returned no audio data")

    return await asyncio.wait_for(asyncio.to_thread(_run), timeout=25.0)


async def _handle_record_file(
    path: str,
    uploaded_files: list,
    extracted_texts: list,
    name_for_log: Optional[str] = None,
) -> None:
    if not path or not os.path.exists(path):
        return
    file_name = name_for_log or os.path.basename(path)
    if path.endswith(".docx"):
        try:
            doc = await asyncio.to_thread(docx.Document, path)
            doc_content = "\n".join(p.text for p in doc.paragraphs)
            part = types.Part.from_text(
                text=f"\n\n--- Contents of {file_name} ---\n{doc_content}\n---------------------------\n"
            )
            extracted_texts.append(part)
        except Exception as e:
            print(f"Failed to read docx {path}: {e}")
    else:
        try:
            uploaded = await asyncio.to_thread(gemini_client.files.upload, file=path)
            max_wait = 30
            waited = 0
            while uploaded.state.name == "PROCESSING" and waited < max_wait:
                await asyncio.sleep(2)
                waited += 2
                uploaded = await asyncio.to_thread(gemini_client.files.get, name=uploaded.name)
            if uploaded.state.name == "ACTIVE":
                uploaded_files.append(uploaded)
            else:
                print(f"File {uploaded.name} did not become ACTIVE (state: {uploaded.state.name}), skipping.")
        except Exception as e:
            print(f"Failed to upload {path}: {e}")


async def _append_record_files(
    health_data: dict,
    tool_name: str,
    contents: list,
) -> AsyncGenerator[str, None]:
    """Process attached health record files and append tool response + file parts to contents."""
    uploaded_files: list = []
    extracted_texts: list = []

    for record in health_data.get("health_records", []):
        if "detail_file_absolute_path" in record:
            path = record["detail_file_absolute_path"]
            if path and os.path.exists(path):
                yield f"*(Processing document: {os.path.basename(path)}...)*\n\n"
                await _handle_record_file(path, uploaded_files, extracted_texts)

        if "additional_files" in record:
            for f in record["additional_files"]:
                path = f.get("absolute_path")
                if path and os.path.exists(path):
                    yield f"*(Processing additional file: {f.get('name', 'document')}...)*\n\n"
                    await _handle_record_file(path, uploaded_files, extracted_texts, f.get("name"))

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_function_response(name=tool_name, response=health_data)],
        )
    )
    for uf in uploaded_files:
        contents.append(uf)
    if extracted_texts:
        contents.append(types.Content(role="user", parts=extracted_texts))


# ---------------------------------------------------------------------------
# Unified chat stream builder (personal + shared, text + voice)
# ---------------------------------------------------------------------------

def build_history_contents(db_messages: list, user_parts: list) -> list:
    contents = []
    for msg in db_messages:
        role = "user" if msg["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))
    contents.append(types.Content(role="user", parts=user_parts))
    return contents


def build_personal_config() -> types.GenerateContentConfig:
    system_instruction = (
        "You are an expert health and wellness assistant. "
        "You have tools to fetch the user's health records and profile. "
        "Be concise, helpful, and format responses in Markdown."
    )
    ai_tools = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="get_health_data",
                description=(
                    "Fetches the user's current health records, charts, and metrics from the database. "
                    "Also includes the user's profile (age, gender, country, address). "
                    "Use this when the user asks about their health, medical records, or when profile "
                    "context would help answer a health question."
                ),
            ),
            types.FunctionDeclaration(
                name="get_user_profile",
                description=(
                    "Fetches the user's personal profile information: name, age, gender, country, "
                    "address, email, and phone. Use this ONLY when the user asks about their personal "
                    "details and does NOT need health records."
                ),
            ),
        ]
    )
    return types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=[ai_tools],
        temperature=0.7,
    )


def build_shared_config() -> types.GenerateContentConfig:
    system_instruction = (
        "You are an expert health and wellness assistant. "
        "You are assisting an authorized viewer who has access to view a patient's shared health records. "
        "You have a tool to fetch the patient's shared health records and profile. "
        "Only answer questions and provide insights based on the permitted records. "
        "Be concise, helpful, and format responses in Markdown."
    )
    ai_tools = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="get_shared_health_data",
                description=(
                    "Fetches the patient's permitted shared health records and profile (name, age, gender, country) "
                    "that were explicitly shared with the current viewer. "
                    "Use this when answering questions about the patient's shared medical records or health status."
                ),
            ),
        ]
    )
    return types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=[ai_tools],
        temperature=0.7,
    )


def create_chat_streaming_response(
    request: Request,
    user_token: str,
    conversation_id: int,
    save_url: str,
    contents: list,
    gemini_config: types.GenerateContentConfig,
    access_key: Optional[str] = None,
    user_text_message: Optional[str] = None,
    audio_bytes: Optional[bytes] = None,
    audio_filename: Optional[str] = None,
    audio_mime_type: Optional[str] = None,
    audio_duration: Optional[int] = None,
) -> StreamingResponse:
    is_voice = audio_bytes is not None

    async def stream_generator():
        full_response = ""
        transcribe_task = (
            asyncio.create_task(transcribe_audio(audio_bytes, audio_mime_type or "audio/webm"))
            if is_voice
            else None
        )

        def _format_transcript_marker(text: str) -> str:
            return f"[[TRANSCRIPT:{json.dumps({'text': text})}]]\n"

        try:
            async for chunk in gemini_stream_chunks(list(contents), gemini_config):
                if await request.is_disconnected():
                    if transcribe_task and not transcribe_task.done():
                        transcribe_task.cancel()
                    return

                if chunk.function_calls:
                    contents.append(chunk.candidates[0].content)

                    for function_call in chunk.function_calls:
                        if function_call.name == "get_health_data":
                            yield "*(Fetching health records...)*\n\n"
                            health_data = await fetch_health_data(user_token)
                            async for status_msg in _append_record_files(health_data, "get_health_data", contents):
                                yield status_msg

                        elif function_call.name == "get_user_profile":
                            yield "*(Fetching profile...)*\n\n"
                            profile_data = await fetch_profile_data(user_token)
                            contents.append(
                                types.Content(
                                    role="user",
                                    parts=[types.Part.from_function_response(
                                        name="get_user_profile",
                                        response=profile_data,
                                    )],
                                )
                            )

                        elif function_call.name == "get_shared_health_data" and access_key:
                            yield "*(Fetching shared health records...)*\n\n"
                            health_data = await fetch_shared_health_data(user_token, access_key)
                            async for status_msg in _append_record_files(health_data, "get_shared_health_data", contents):
                                yield status_msg

                    async for second_chunk in gemini_stream_chunks(list(contents), gemini_config):
                        if await request.is_disconnected():
                            if transcribe_task and not transcribe_task.done():
                                transcribe_task.cancel()
                            return
                        if second_chunk.text:
                            full_response += second_chunk.text
                            yield second_chunk.text
                    break

                elif chunk.text:
                    full_response += chunk.text
                    yield chunk.text

            resolved_user_message = user_text_message or ""
            if transcribe_task:
                resolved_user_message = await transcribe_task
                yield f"\n{_format_transcript_marker(resolved_user_message)}"

            if full_response and not await request.is_disconnected():
                await save_chat_interaction(
                    save_url=save_url,
                    user_token=user_token,
                    conversation_id=conversation_id,
                    user_message=resolved_user_message or "[Voice Note]",
                    assistant_message=full_response,
                    message_type="voice" if is_voice else "text",
                    audio_bytes=audio_bytes,
                    audio_filename=audio_filename,
                    audio_mime_type=audio_mime_type,
                    audio_duration=audio_duration,
                )

        except asyncio.CancelledError:
            if transcribe_task and not transcribe_task.done():
                transcribe_task.cancel()
            return
        except Exception as e:
            if transcribe_task and not transcribe_task.done():
                transcribe_task.cancel()
            yield f"\n\nError: {str(e)}"

    return StreamingResponse(
        stream_generator(),
        media_type="text/plain",
        headers={
            "X-Conversation-ID": str(conversation_id),
            "Access-Control-Expose-Headers": "X-Conversation-ID",
        },
    )


# ---------------------------------------------------------------------------
# Text chat endpoints
# ---------------------------------------------------------------------------

@app.post("/chat/stream")
async def chat_stream(request: Request, chat_req: ChatRequest):
    user_token = extract_bearer_token(request)
    conversation_id, db_messages = await fetch_chat_context(
        context_url=f"{LARAVEL_API_URL}/internal/chat/context",
        user_token=user_token,
        conversation_id=chat_req.conversation_id,
        default_error_message="Unauthorized by Laravel backend",
    )
    contents = build_history_contents(db_messages, [types.Part.from_text(text=chat_req.message)])

    return create_chat_streaming_response(
        request=request,
        user_token=user_token,
        conversation_id=conversation_id,
        save_url=f"{LARAVEL_API_URL}/internal/chat/save",
        contents=contents,
        gemini_config=build_personal_config(),
        user_text_message=chat_req.message,
    )


@app.post("/chat/shared/stream")
async def chat_shared_stream(request: Request, chat_req: SharedChatRequest):
    user_token = extract_bearer_token(request)
    conversation_id, db_messages = await fetch_chat_context(
        context_url=f"{LARAVEL_API_URL}/record_access/view/{chat_req.access_key}/ai/context",
        user_token=user_token,
        conversation_id=chat_req.conversation_id,
        default_error_message="Access revoked or unauthorized by backend",
    )
    contents = build_history_contents(db_messages, [types.Part.from_text(text=chat_req.message)])

    return create_chat_streaming_response(
        request=request,
        user_token=user_token,
        conversation_id=conversation_id,
        save_url=f"{LARAVEL_API_URL}/record_access/view/{chat_req.access_key}/ai/save",
        contents=contents,
        gemini_config=build_shared_config(),
        access_key=chat_req.access_key,
        user_text_message=chat_req.message,
    )


# ---------------------------------------------------------------------------
# Voice note chat endpoints
# ---------------------------------------------------------------------------

def _build_voice_user_parts(audio_bytes: bytes, mime_type: str, caption: Optional[str]) -> list:
    prompt_hint = (
        "The user asked their question in the attached voice note. "
        "Listen carefully and answer concisely in Markdown, using your tools if health records or profile context are needed."
    )
    if caption and caption.strip():
        prompt_hint = f"{prompt_hint}\n\nUser note: {caption.strip()}"

    return [
        types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
        types.Part.from_text(text=prompt_hint),
    ]


@app.post("/chat/voice/stream")
async def chat_voice_stream(
    request: Request,
    audio: UploadFile = File(...),
    conversation_id: Optional[int] = Form(None),
    duration: Optional[int] = Form(None),
    caption: Optional[str] = Form(None),
):
    user_token = extract_bearer_token(request)
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload")
    if len(audio_bytes) > MAX_VOICE_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Voice note exceeds 15 MB limit")

    mime_type, safe_filename = normalize_audio_upload(audio.content_type, audio.filename)
    resolved_conv_id, db_messages = await fetch_chat_context(
        context_url=f"{LARAVEL_API_URL}/internal/chat/context",
        user_token=user_token,
        conversation_id=conversation_id,
        default_error_message="Unauthorized by Laravel backend",
    )
    contents = build_history_contents(
        db_messages,
        _build_voice_user_parts(audio_bytes, mime_type, caption),
    )

    return create_chat_streaming_response(
        request=request,
        user_token=user_token,
        conversation_id=resolved_conv_id,
        save_url=f"{LARAVEL_API_URL}/internal/chat/save",
        contents=contents,
        gemini_config=build_personal_config(),
        audio_bytes=audio_bytes,
        audio_filename=safe_filename,
        audio_mime_type=mime_type,
        audio_duration=duration,
    )


@app.post("/chat/shared/voice/stream")
async def chat_shared_voice_stream(
    request: Request,
    access_key: str = Form(...),
    audio: UploadFile = File(...),
    conversation_id: Optional[int] = Form(None),
    duration: Optional[int] = Form(None),
    caption: Optional[str] = Form(None),
):
    user_token = extract_bearer_token(request)
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload")
    if len(audio_bytes) > MAX_VOICE_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Voice note exceeds 15 MB limit")

    mime_type, safe_filename = normalize_audio_upload(audio.content_type, audio.filename)
    resolved_conv_id, db_messages = await fetch_chat_context(
        context_url=f"{LARAVEL_API_URL}/record_access/view/{access_key}/ai/context",
        user_token=user_token,
        conversation_id=conversation_id,
        default_error_message="Access revoked or unauthorized by backend",
    )
    contents = build_history_contents(
        db_messages,
        _build_voice_user_parts(audio_bytes, mime_type, caption),
    )

    return create_chat_streaming_response(
        request=request,
        user_token=user_token,
        conversation_id=resolved_conv_id,
        save_url=f"{LARAVEL_API_URL}/record_access/view/{access_key}/ai/save",
        contents=contents,
        gemini_config=build_shared_config(),
        access_key=access_key,
        audio_bytes=audio_bytes,
        audio_filename=safe_filename,
        audio_mime_type=mime_type,
        audio_duration=duration,
    )


# ---------------------------------------------------------------------------
# Text-to-Speech endpoint (for Voice Chat mode & manual replay)
# ---------------------------------------------------------------------------

@app.post("/chat/tts")
async def text_to_speech(request: Request, tts_req: TtsRequest):
    extract_bearer_token(request)
    clean_text = clean_text_for_tts(tts_req.text)
    if not clean_text:
        raise HTTPException(status_code=400, detail="No speakable text provided")
    if len(clean_text) > MAX_TTS_CHARS:
        clean_text = clean_text[:MAX_TTS_CHARS]

    voice_name = (tts_req.voice or GEMINI_TTS_VOICE).strip() or GEMINI_TTS_VOICE
    try:
        audio_bytes, media_type = await synthesize_speech(clean_text, voice_name)
        return Response(content=audio_bytes, media_type=media_type)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"TTS generation failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
