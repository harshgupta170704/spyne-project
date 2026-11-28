# Spyne WhatsApp Car Dent-Repair Bot & Studio

An end-to-end **WhatsApp Cloud API Bot + Web Studio Simulator** where car owners or dealership staff send photos of dented/scratched vehicles and receive AI-repaired **"After Repair"** preview photos with structured body-damage inspection estimates.

## Features

- **Meta WhatsApp Cloud API Webhook (`GET / POST /api/webhook/whatsapp`)**:
  - Constant-time `X-Hub-Signature-256` HMAC-SHA256 verification over raw request bytes.
  - Immediate `200 OK` async background processing + SQLite `message_id` deduplication.
  - SSRF-guarded media downloading (within Meta's 5-minute temporary URL window) & outbound image/interactive button replies.
- **Multi-Provider AI Dent-Repair Pipeline**:
  - **Google Gemini** (`google-genai`: `gemini-2.5-flash` damage analysis + `gemini-2.5-flash-image` dent removal).
  - **OpenAI** (`gpt-4o-mini` damage analysis + `gpt-image-1.5` image editing).
  - **Local Demo Engine** (works immediately offline with realistic sample before/after pairs + Pillow/NumPy surface smoothing for custom uploads).
- **Three Repair Modes**:
  - `Fix Dents Only` (removes dents/scratches while preserving the exact car & outdoor backdrop)
  - `Fix + Showroom` (repairs bodywork and places the vehicle into a bright Spyne-style cyclorama studio)
  - `Full Paint Polish` (dent removal + gloss/clear-coat detailing)
- **React + Vite + Tailwind Web Studio**:
  - Interactive **WhatsApp Bot Simulator** with drag-and-drop upload and 1-click sample dented cars.
  - Interactive **Before / After Comparison Slider** + zone-by-zone damage breakdown.
  - **Repair History Gallery** and **Webhook Signature Tester / Inspector Console**.

## Quick Start

### 1. Backend Setup (`uv`)

```powershell
cd backend
Copy-Item .env.example .env
uv sync
uv run uvicorn app.main:app --reload --port 8000
```

### 2. Frontend Setup (`npm`)

```powershell
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** (or build the frontend once with `npm run build` and serve everything on **http://localhost:8000**).

Or run both dev servers at once from the project root:

```powershell
.\start.ps1
```

## Connecting Real WhatsApp & AI Keys

Edit `backend/.env`:
- Add `GEMINI_API_KEY` (Google AI Studio) and/or `OPENAI_API_KEY` for real generative dent repair on any car photo.
- Add `WHATSAPP_VERIFY_TOKEN`, `WHATSAPP_APP_SECRET`, `WHATSAPP_ACCESS_TOKEN`, and `WHATSAPP_PHONE_NUMBER_ID` from the Meta Developer App Dashboard.
- Point your Meta WhatsApp Webhook Callback URL (via ngrok or Cloudflare Tunnel) to `https://<your-domain>/api/webhook/whatsapp`.

## Running Tests

```powershell
cd backend
uv run pytest -v
```
