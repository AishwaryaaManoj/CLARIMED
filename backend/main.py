import base64
import os
from io import BytesIO
from pathlib import Path
from typing import Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError
import pytesseract
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

ENV_PATH = Path(__file__).resolve().parent / ".env"
_ENV_MTIME: Optional[float] = None


def _refresh_env() -> None:
    """Load backend/.env from its absolute path and reload if modified on disk."""
    global _ENV_MTIME
    if not ENV_PATH.exists():
        return
    mtime = ENV_PATH.stat().st_mtime
    if _ENV_MTIME != mtime:
        load_dotenv(dotenv_path=ENV_PATH, override=True)
        _ENV_MTIME = mtime


_refresh_env()

# On Windows, if Tesseract is not on PATH, set TESSERACT_CMD in .env.
if os.getenv("TESSERACT_CMD"):
    pytesseract.pytesseract.tesseract_cmd = os.getenv("TESSERACT_CMD")

app = FastAPI(title="CLARIMED API", version="0.1.0")

extra_origins = [
    o.strip().rstrip("/")
    for o in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        *extra_origins,
    ],
    allow_origin_regex=r"^https://[a-z0-9-]+(--[a-z0-9-]+)?\.netlify\.app$",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"
SARVAM_TTS_MODEL = "bulbul:v4-flash"
SARVAM_SPEAKERS = {
    "en-IN": "ishita_en_medical",
    "hi-IN": "ritu_hi_medical",
    "kn-IN": "chaitra_kn_conversation",
    "ta-IN": "vijay_ta_narration",
    "te-IN": "kavitha_te_conversation",
    "ml-IN": "ishita_en_medical",
    "bn-IN": "roopa_bn_conversational",
    "mr-IN": "ishita_mr_conversational",
}


def gemini_client():
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise HTTPException(
            status_code=503,
            detail="Gemini is not configured. Add GEMINI_API_KEY to backend/.env."
        )
    return genai.Client(
        api_key=key,
        http_options=types.HttpOptions(timeout=20000),
    )


class ExplainRequest(BaseModel):
    extracted_text: str = Field(min_length=1, max_length=12000)
    language: str = "English"
    style: str = "Simple"


class ChatMessage(BaseModel):
    role: str
    text: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1500)
    prescription_text: str = Field(default="", max_length=12000)
    language: str = "English"
    history: list[ChatMessage] = Field(default_factory=list)


class MedicineItem(BaseModel):
    name: str
    dosage: str
    frequency: str
    duration: str
    instructions: str
    uncertain: bool = False
    uncertainty_note: str = ""


class VisionScanResult(BaseModel):
    raw_transcription: str
    medicines: list[MedicineItem]
    uncertain_fields: list[str]
    translated_summary: str = ""
    notes: str = ""


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "CLARIMED API"}


def _call_gemini_models(
    client: genai.Client,
    contents,
    config: Optional[types.GenerateContentConfig] = None,
) -> tuple[str, str]:
    """Call Gemini models in fallback order and return (response_text, model_used)."""
    models = [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-3.1-flash-lite",
    ]
    errors = []

    for model in models:
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            if response.text:
                return response.text, model
            errors.append(f"{model}: Empty response")
        except Exception as exc:
            errors.append(f"{model}: {str(exc)}")

    raise HTTPException(
        status_code=503,
        detail="All available Gemini models failed. Please try again later."
    )


def _format_scan_text(result: VisionScanResult) -> str:
    """Format structured Vision extraction into editable text for manual review."""
    lines = []
    if result.raw_transcription.strip():
        lines.append(result.raw_transcription.strip())

    if result.medicines:
        lines.append("")
        lines.append("Structured medicines (review and correct any [UNCERTAIN] items):")
        for idx, med in enumerate(result.medicines, start=1):
            flag = " [UNCERTAIN]" if med.uncertain else ""
            parts = [med.name, med.dosage, med.frequency, med.duration, med.instructions]
            summary = " | ".join(p.strip() for p in parts if p and p.strip())
            line = f"{idx}. {summary}{flag}"
            if med.uncertain and med.uncertainty_note.strip():
                line += f" ({med.uncertainty_note.strip()})"
            lines.append(line)

    if result.uncertain_fields:
        lines.append("")
        lines.append("Uncertain fields: " + ", ".join(result.uncertain_fields))

    return "\n".join(lines).strip()


@app.post("/api/scan")
async def scan_prescription(
    file: UploadFile = File(...),
    language: str = Form("English")
):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Upload a JPG, PNG or WebP image.")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image must be smaller than 8 MB.")

    try:
        image = Image.open(BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="The image could not be opened.")

    # Retain Tesseract OCR for printed text; never treat OCR alone as verified.
    tesseract_text = ""
    tesseract_error = None
    try:
        tesseract_text = pytesseract.image_to_string(image, lang="eng").strip()
    except pytesseract.pytesseract.TesseractNotFoundError:
        tesseract_error = "Tesseract is not installed or not on PATH. Follow README setup steps."
    except pytesseract.TesseractError as exc:
        tesseract_error = f"OCR failed: {exc}"

    # Use Gemini Vision on the original uploaded image for handwritten/complex prescriptions.
    if os.getenv("GEMINI_API_KEY"):
        translation_instruction = (
            f'- Also provide `translated_summary` in {language}: translate the extracted prescription information clearly into {language}, while keeping original medicine names, strengths, dosages, frequencies, durations, numerical values, and `[UNCERTAIN]` markers intact.'
            if language.strip().lower() != "english"
            else '- Leave `translated_summary` as an empty string "".'
        )
        vision_prompt = f"""
        You are CLARIMED's prescription OCR and handwriting transcription assistant.
        Carefully read the attached prescription image (which may be handwritten or printed).

        Strict safety rules:
        - Transcribe ONLY what is visibly written in the image.
        - NEVER guess, autocomplete, or infer ambiguous medicine names, numbers, decimal points, units, or dosages.
        - If any word, medicine name, dosage, frequency, or duration is smudged, illegible, or ambiguous:
          1. Mark that item's `uncertain` field as true.
          2. Include `[UNCERTAIN]` next to the unclear text in `raw_transcription` and in the affected field.
          3. Explain what is unclear in `uncertainty_note` and add a short label to `uncertain_fields`.
        - If a field is not written on the prescription, leave it as an empty string "".
        {translation_instruction}
        """
        try:
            client = gemini_client()
            image_part = types.Part.from_bytes(data=data, mime_type=file.content_type)
            raw_json, model_used = _call_gemini_models(
                client,
                contents=[image_part, vision_prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=VisionScanResult,
                ),
            )
            vision_result = VisionScanResult.model_validate_json(raw_json)
            formatted_text = _format_scan_text(vision_result)
            if not formatted_text and tesseract_text:
                formatted_text = tesseract_text

            if not formatted_text:
                return {
                    "extracted_text": "",
                    "translated_text": "",
                    "ocr_text": tesseract_text,
                    "medicines": [],
                    "uncertain_fields": [],
                    "vision_used": True,
                    "model_used": model_used,
                    "message": "No readable text found. Try a sharper, well-lit image.",
                    "language": language,
                }

            has_uncertain = bool(vision_result.uncertain_fields) or any(
                m.uncertain for m in vision_result.medicines
            )
            msg = (
                "Text extracted with Gemini Vision. Please review and correct [UNCERTAIN] items before explaining."
                if has_uncertain
                else "Text extracted successfully with Gemini Vision."
            )
            return {
                "extracted_text": formatted_text,
                "translated_text": vision_result.translated_summary.strip(),
                "ocr_text": tesseract_text,
                "medicines": [m.model_dump() for m in vision_result.medicines],
                "uncertain_fields": vision_result.uncertain_fields,
                "vision_used": True,
                "model_used": model_used,
                "message": msg,
                "language": language,
            }
        except HTTPException:
            if not tesseract_text:
                raise
        except Exception:
            if not tesseract_text:
                raise

    if tesseract_error and not tesseract_text:
        status = 503 if "Tesseract is not installed" in tesseract_error else 500
        raise HTTPException(status_code=status, detail=tesseract_error)

    if not tesseract_text:
        return {
            "extracted_text": "",
            "translated_text": "",
            "ocr_text": "",
            "medicines": [],
            "uncertain_fields": [],
            "vision_used": False,
            "message": "No readable printed text found. Try a sharper, well-lit image.",
            "language": language,
        }
    return {
        "extracted_text": tesseract_text,
        "translated_text": "",
        "ocr_text": tesseract_text,
        "medicines": [],
        "uncertain_fields": [],
        "vision_used": False,
        "message": "Text extracted successfully with Tesseract OCR.",
        "language": language,
    }


def _generate_gemini_text(client: genai.Client, prompt: str) -> tuple[str, str]:
    """Generate plain text with Gemini, falling back across configured models."""
    return _call_gemini_models(client, contents=prompt)


@app.post("/api/explain")
async def explain_prescription(request: ExplainRequest):
    client = gemini_client()

    prompt = f"""
    You are CLARIMED, a prescription accessibility assistant.

    Write the ENTIRE response in simple {request.language} (using the native script of {request.language} when {request.language} is not English).
    Use a {request.style} style.

    Rules:
    - Explain only what is explicitly written in the prescription text.
    - Explain the general purpose of each medicine only when sufficiently supported; never invent missing instructions.
    - Preserve original medicine names and all numerical values (strengths, dosages, frequencies, durations).
    - Explicitly mention any items marked [UNCERTAIN] or unclear, and remind the user to verify unclear details with a doctor or pharmacist.
    - Do not diagnose or recommend changing prescribed medication.
    - Organize the explanation into clear, simple points.
    - Use plain text only. Do not use Markdown formatting (#, *, **, ***, backticks, or decorative symbols).
    - Make the explanation suitable for reading aloud using text-to-speech.

    Prescription text:
    {request.extracted_text}
    """

    explanation, model_used = _generate_gemini_text(client, prompt)
    return {
        "explanation": explanation,
        "language": request.language,
        "model_used": model_used
    }


@app.post("/api/chat")
async def chat_about_prescription(request: ChatRequest):
    client = gemini_client()
    context = request.prescription_text.strip() or "(No prescription text provided yet.)"
    recent_history = request.history[-8:]
    history_block = "\n".join(
        f"{'User' if m.role == 'user' else 'CLARIMED'}: {m.text.strip()}"
        for m in recent_history
        if m.text.strip()
    ) or "(No previous messages.)"

    prompt = f"""
    You are CLARIMED, a prescription accessibility assistant.

    Write your ENTIRE response in simple {request.language} (using the native script of {request.language} when {request.language} is not English).

    Rules:
    - Base your answer on the provided prescription text and conversation history when relevant.
    - Preserve original medicine names and all numerical values (strengths, dosages, frequencies, durations).
    - Do not invent medicine names, dosages, timings, or medical instructions.
    - Do not diagnose or recommend changes to medication.
    - If anything is marked [UNCERTAIN], unclear, or requires a clinical decision, advise confirming with a doctor or pharmacist.
    - Use plain text only (no Markdown formatting, #, *, **, or backticks) so it is suitable for text-to-speech.

    Prescription context:
    {context}

    Recent conversation:
    {history_block}

    User question:
    {request.question}
    """

    answer, model_used = _generate_gemini_text(client, prompt)
    return {
        "answer": answer,
        "language": request.language,
        "model_used": model_used
    }


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2500)
    language_code: str = Field(min_length=2, max_length=16)


@app.get("/api/tts/status")
def tts_status():
    _refresh_env()
    configured = bool((os.getenv("SARVAM_API_KEY") or "").strip())
    return {
        "configured": configured,
        "model": SARVAM_TTS_MODEL,
        "languages": list(SARVAM_SPEAKERS.keys()),
    }


@app.post("/api/tts")
async def text_to_speech(request: TTSRequest):
    _refresh_env()
    lang_code = request.language_code.strip()
    speaker = SARVAM_SPEAKERS.get(lang_code)
    if not speaker:
        supported = ", ".join(SARVAM_SPEAKERS.keys())
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language_code '{lang_code}'. Supported: {supported}."
        )

    clean_text = request.text.strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text for speech synthesis cannot be empty.")

    api_key = (os.getenv("SARVAM_API_KEY") or "").strip()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="Sarvam AI TTS is not configured. Add SARVAM_API_KEY to backend/.env."
        )

    payload = {
        "text": clean_text,
        "language_code": lang_code,
        "model": SARVAM_TTS_MODEL,
        "speaker": speaker,
        "output_audio_codec": "mp3",
        "enable_preprocessing": True,
    }

    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            resp = await client.post(
                SARVAM_TTS_URL,
                headers={
                    "api-subscription-key": api_key,
                    "Content-Type": "application/json",
                },
                json=payload,
            )
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Sarvam TTS request timed out. Please try again.")
    except httpx.HTTPError:
        raise HTTPException(status_code=502, detail="Could not reach Sarvam TTS service.")

    if resp.status_code in (401, 403):
        raise HTTPException(
            status_code=502,
            detail="Sarvam TTS authentication failed. Check SARVAM_API_KEY in backend/.env."
        )
    if resp.status_code == 429:
        raise HTTPException(
            status_code=429,
            detail="Sarvam TTS rate limit reached. Please wait a moment and try again."
        )
    if resp.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"Sarvam TTS failed with status {resp.status_code}."
        )

    try:
        data = resp.json()
        audios = data.get("audios") or []
        if not audios or not isinstance(audios[0], str):
            raise ValueError("Missing audio payload")
        audio_bytes = base64.b64decode(audios[0], validate=True)
        if not audio_bytes:
            raise ValueError("Empty audio payload")
    except Exception:
        raise HTTPException(status_code=502, detail="Sarvam TTS returned an invalid audio response.")

    return Response(content=audio_bytes, media_type="audio/mpeg")
