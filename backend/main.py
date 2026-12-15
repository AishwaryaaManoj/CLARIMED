import os
from io import BytesIO
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
import pytesseract
from pydantic import BaseModel, Field
from google import genai

load_dotenv()

# On Windows, if Tesseract is not on PATH, set TESSERACT_CMD in .env.
if os.getenv("TESSERACT_CMD"):
    pytesseract.pytesseract.tesseract_cmd = os.getenv("TESSERACT_CMD")

app = FastAPI(title="CLARIMED API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500", "http://localhost:5500",
                   "http://127.0.0.1:8000", "http://localhost:8000"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def gemini_client():
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise HTTPException(
            status_code=503,
            detail="Gemini is not configured. Add GEMINI_API_KEY to backend/.env."
        )
    return genai.Client(api_key=key)


class ExplainRequest(BaseModel):
    extracted_text: str = Field(min_length=1, max_length=12000)
    language: str = "English"
    style: str = "Simple"


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1500)
    prescription_text: str = Field(default="", max_length=12000)
    language: str = "English"


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "CLARIMED API"}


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

    # OCR only reads visible text. It does not verify medicine or dosage accuracy.
    try:
        extracted = pytesseract.image_to_string(image, lang="eng").strip()
    except pytesseract.pytesseract.TesseractNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Tesseract is not installed or not on PATH. Follow README setup steps."
        )
    except pytesseract.TesseractError as exc:
        raise HTTPException(status_code=500, detail=f"OCR failed: {exc}")

    if not extracted:
        return {
            "extracted_text": "",
            "message": "No readable printed text found. Try a sharper, well-lit image.",
            "language": language
        }
    return {
        "extracted_text": extracted,
        "message": "Text extracted successfully.",
        "language": language
    }


@app.post("/api/explain")
async def explain_prescription(request: ExplainRequest):
    client = gemini_client()

    prompt = f"""
    You are CLARIMED, a prescription accessibility assistant.

    Explain the following prescription in simple {request.language}.
    Use a {request.style} style.

    Rules:
    - Explain only what is explicitly written.
    - Do not invent medicine names, dosages, or timings.
    - If anything is unclear, say it needs confirmation from a doctor or pharmacist.
    - Do not diagnose or recommend changes to medication.
    - Organize the explanation into clear, simple points.
    - Use plain text only. Do not use Markdown formatting.
    - Never use #, *, **, ***, backticks, or Markdown headings.
    - Do not use decorative symbols or formatting characters.
    - Use simple numbered points or short paragraphs.
    - Make the explanation suitable for reading aloud using text-to-speech.

    Prescription text:
    {request.extracted_text}
    """

    models = [
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash-lite"
    ]

    errors = []

    for model in models:
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt
            )

            if response.text:
                return {
                    "explanation": response.text,
                    "language": request.language,
                    "model_used": model
                }

            errors.append(f"{model}: Empty response")

        except Exception as exc:
            errors.append(f"{model}: {str(exc)}")
            continue

    raise HTTPException(
        status_code=503,
        detail={
            "message": "All available Gemini models failed. Please try again later.",
            "errors": errors
        }
    )
