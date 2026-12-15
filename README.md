# CLARIMED — Backend starter (v0.1)

This is a local development starter for the CLARIMED societal project. It uses:
- Frontend: HTML, CSS, JavaScript
- Backend: Python + FastAPI
- OCR: Tesseract (printed/typed text only in this first version)
- AI: Gemini API through Google's official `google-genai` Python SDK
- Voice prototype: browser speech recognition + speech synthesis

## 1. Requirements

Install:
1. Python 3.10 or newer
2. Tesseract OCR engine
3. Google Gemini API key (for AI explanation and chat)

### Install Tesseract on Windows
Download and install the Windows Tesseract OCR installer. During installation, note the path to `tesseract.exe`, commonly:
`C:\Program Files\Tesseract-OCR\tesseract.exe`

If the command `tesseract --version` works in a new terminal, it is on PATH. Otherwise, put its full path in `backend/.env` as `TESSERACT_CMD`.

Tesseract engine installation is separate from installing the Python `pytesseract` package.

## 2. Set up the backend

Open a terminal in the `backend` folder:

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your own Gemini API key:

```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.8-flash
```

Never upload `.env` to GitHub. Add it to `.gitignore`.

If Tesseract is not on PATH, also add (adjust the path if needed):

```env
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

Start the backend:

```powershell
uvicorn main:app --reload
```

Check:
- API health: http://127.0.0.1:8000/api/health
- Interactive API docs: http://127.0.0.1:8000/docs

## 3. Open the frontend

In VS Code, open the project folder. Use the Live Server extension on `frontend/index.html`, or run:

```powershell
cd frontend
py -m http.server 5500
```

Then open http://127.0.0.1:5500

Keep the backend terminal running at the same time.

## 4. API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Check backend |
| POST | `/api/scan` | Upload printed prescription image and OCR it |
| POST | `/api/explain` | Ask Gemini to explain extracted text in selected language |
| POST | `/api/chat` | Ask a question with prescription context |

The file upload uses FastAPI `UploadFile` and multipart form data. See the FastAPI request-files documentation.

## 5. What to test

Use fictional/sample typed prescriptions only:
- Clear printed text
- Slightly blurred printed text
- Low-light image
- Cropped image
- Empty/unsupported file
- English source with each supported target language
- Voice input and spoken output in Chrome

For each OCR test, compare the returned text character-by-character with the source image. Pay special attention to medicine names, numbers, decimal points, units and frequency. Do not interpret OCR output as a verified prescription.

## 6. Current limitations

- Handwriting is deliberately out of scope for this version.
- Only JPG, PNG and WebP images are accepted; PDF support is a later task.
- OCR currently uses English Tesseract data.
- Translation is requested from Gemini as part of the explanation; it is not independently verified.
- Browser speech recognition and voices vary by browser, operating system and installed language packs. Multilingual support must be tested on the actual demo device.
- Reminders are not persistent and do not send notifications yet.
- No user accounts, database, encryption-at-rest, audit logs or production security are included.
- Do not upload real patient prescriptions. Use fictional or properly consented, de-identified test samples.

## 7. Suggested next tasks for the team

1. Get the local OCR + backend running.
2. Test OCR on 10–15 fictional typed prescription samples.
3. Record OCR errors in medicine names and numeric instructions.
4. Add PDF support after image OCR works.
5. Evaluate translation with fluent speakers.
6. Improve the voice experience and add a clear stop/listen control.
7. Add database-backed reminders only after deciding privacy and authentication requirements.

## Medical safety design

CLARIMED is an accessibility aid, not a diagnostic or prescribing system. The backend prompts explicitly prohibit inventing or changing doses and require unclear content to be referred to a doctor or pharmacist. This is a prototype safeguard, not a clinical validation or regulatory approval.
