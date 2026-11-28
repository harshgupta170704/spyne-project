<p align="center">
  <img src="docs/hero.jpg" alt="Spyne Dent-Fix Studio — dented car before, AI-repaired showroom car after" width="100%">
</p>

<h1 align="center">Spyne Dent-Fix Studio</h1>

<p align="center">
  <b>WhatsApp bot + web studio that turns a photo of a dented car into an AI "after repair" preview and a body-shop damage estimate.</b>
</p>

<p align="center">
  <a href="https://spyne-dent-fix.onrender.com"><b>🚀 Live demo → spyne-dent-fix.onrender.com</b></a><br>
  <sub>Free hosting: the first load after a quiet period takes ~50 seconds to wake up.</sub>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white">
  <img alt="React" src="https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black">
  <img alt="Vite" src="https://img.shields.io/badge/Vite-5-646CFF?logo=vite&logoColor=white">
  <img alt="Tailwind" src="https://img.shields.io/badge/Tailwind-3-06B6D4?logo=tailwindcss&logoColor=white">
  <img alt="WhatsApp Cloud API" src="https://img.shields.io/badge/WhatsApp-Cloud%20API-25D366?logo=whatsapp&logoColor=white">
  <img alt="Render" src="https://img.shields.io/badge/Deploy-Render-46E3B7?logo=render&logoColor=black">
</p>

---

## How it works

A car owner or dealership sends a photo of a damaged car to a WhatsApp number (or uploads it in the web simulator). The bot:

1. **Inspects** the photo with a vision model and returns a structured report: vehicle, overall severity, damaged zones, repair hours and cost range.
2. **Grounds** the estimate with a live web search (Google Search on Gemini, web plugin on OpenRouter).
3. **Repairs** the image: removes dents, scratches and scuffs while keeping the same car, angle and plates.
4. **Replies** with the after-repair image, the estimate, and buttons to re-render in another style.

### Before → After

| Damaged photo | Fix Dents Only | Fix + Showroom |
|:---:|:---:|:---:|
| <img src="backend/assets/samples/sedan_before.jpg" width="260"> | <img src="backend/assets/samples/sedan_after.jpg" width="260"> | <img src="backend/assets/samples/sedan_showroom.jpg" width="260"> |
| <img src="backend/assets/samples/suv_before.jpg" width="260"> | <img src="backend/assets/samples/suv_after.jpg" width="260"> | <img src="backend/assets/samples/suv_showroom.jpg" width="260"> |

These sample pairs ship with the repo, so the simulator gives one-click results without any API keys.

### Repair modes

| Mode | What it does |
|---|---|
| **Fix Dents Only** | Removes dents and scratches and keeps the original background |
| **Fix + Showroom** | Repairs the body and moves the car into a bright studio cyclorama |
| **Full Paint Polish** | Repairs, then polishes the clear coat, wheels and tyres |

Users can switch modes with the WhatsApp buttons or by typing words like `showroom`, `polish` or `dent`.

---

## Architecture

```mermaid
flowchart LR
    U[WhatsApp user] -->|photo| M[Meta Cloud API]
    M -->|signed webhook| W["/api/webhook/whatsapp"]
    S[Web simulator<br/>React + Vite] -->|upload / sample| SIM["/api/simulator/upload"]
    W --> O[Bot orchestrator]
    SIM --> O
    O --> R{AI provider router}
    R --> N[Nemotron VL<br/>OpenRouter / NIM]
    R --> G[Gemini 2.5<br/>vision + image]
    R --> Q[Qwen VL]
    R --> OA[OpenAI<br/>gpt-image]
    R --> D[Offline demo engine]
    O --> DB[(SQLite<br/>jobs, chats, events)]
    O -->|after image + buttons| M
```

### AI providers

`AI_PROVIDER=auto` tries the configured providers in this order and falls back to the next one if a call fails:

| Order | Provider | Damage report | After image |
|:---:|---|---|---|
| 1 | **Nemotron VL** (OpenRouter, with key rotation, or NVIDIA NIM) | Nemotron vision + web search | Local paint-restoration engine |
| 2 | **Gemini** (`gemini-2.5-flash` + `gemini-2.5-flash-image`) | Gemini vision + Google Search | **Generative edit**, or the local engine if image quota is used up |
| 3 | **Qwen VL** (DashScope) | Qwen vision | Local paint-restoration engine |
| 4 | **OpenAI** (`gpt-4o-mini` + `gpt-image-1.5`) | GPT vision | **Generative edit**, supports a brush mask |
| 5 | **Demo** (always available) | Built-in sample reports | Bundled sample pairs, or the local engine for custom photos |

For photo-realistic generated repairs, use **OpenAI**, or **Gemini** with image-generation quota. You can pick the provider at runtime in the *Webhook & AI Console* tab.

The local paint-restoration engine (NumPy + Pillow) detects rust, scratches, bare metal and scuffs in HSV colour space, fills them with the car's main paint colour, and smooths the result with multi-scale diffusion.

---

## Features

**WhatsApp Cloud API bot**
- Webhook handshake (`GET`) and `X-Hub-Signature-256` HMAC-SHA256 check on the raw body, compared in constant time
- Replies `200 OK` immediately and processes in the background, with `message_id` deduplication in SQLite against Meta retries
- Media downloads restricted to HTTPS on Meta/WhatsApp hosts (SSRF guard), with a size limit while streaming
- Sends images and interactive reply buttons, and logs every outbound call

**Web studio**
- WhatsApp-style simulator with drag-and-drop upload and one-click sample cars
- Brush tool to mark the exact dent region (sent to the AI as a mask)
- Before/after comparison slider and a zone-by-zone damage breakdown
- Repair history gallery
- Webhook console: send signed or unsigned test payloads and inspect the logged events

---

## Quick start

### Prerequisites
- Python 3.12+ and [`uv`](https://docs.astral.sh/uv/)
- Node.js 20+

### 1. Backend

```bash
cd backend
cp .env.example .env        # PowerShell: Copy-Item .env.example .env
uv sync
uv run uvicorn app.main:app --reload --port 8000
```

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173**. The Vite dev server forwards `/api`, `/media` and `/samples` to the backend on port 8000.

On Windows, `.\start.ps1` starts both servers at once.

> With no API keys at all, the app runs fully offline on the demo engine.

### Single-server mode

Build the UI once and FastAPI serves both the UI and the API from one port:

```bash
cd frontend && npm run build
cd ../backend && uv run uvicorn app.main:app --port 8000
```

Open **http://localhost:8000**.

### Deploy to Render

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/harshgupta170704/spyne-project)

The repo includes a [`render.yaml`](render.yaml) blueprint:

1. In the Render dashboard, choose **New → Blueprint** and pick this repository (or click the button above).
2. Fill in the API keys you have when prompted. Any you leave blank are skipped, and with none set the demo engine is used.
3. Render builds the React UI, installs the backend, and serves the app at `https://<service-name>.onrender.com`.
4. For WhatsApp, set the Meta callback URL to `https://<service-name>.onrender.com/api/webhook/whatsapp`. Use the `WHATSAPP_VERIFY_TOKEN` value Render generated (shown under the service's **Environment** tab).

> **Free-plan limits:** the service sleeps after 15 minutes without traffic, so the first request after that takes about 50 seconds. The disk is wiped on every redeploy or restart, so the repair history and images are lost then. Attach a Render disk at `/app/backend/storage` (paid plans) if you need to keep them.

---

## Configuration

All settings are in `backend/.env` (see [`backend/.env.example`](backend/.env.example)).

| Variable | Purpose |
|---|---|
| `AI_PROVIDER` | `auto` \| `nemotron` \| `gemini` \| `qwen` \| `openai` \| `demo` |
| `AI_ALLOW_DEMO_FALLBACK` | Fall back to the demo engine when the chosen provider fails |
| `GEMINI_API_KEY` | [Google AI Studio](https://aistudio.google.com/apikey) key |
| `OPENROUTER_API_KEY` | One or more [OpenRouter](https://openrouter.ai/keys) keys, comma-separated for rotation |
| `NEMOTRON_API_KEY` | Direct NVIDIA NIM key (optional if using OpenRouter) |
| `QWEN_API_KEY` | Alibaba DashScope key |
| `OPENAI_API_KEY` | OpenAI key |
| `WHATSAPP_VERIFY_TOKEN` | Token you enter in the Meta webhook setup |
| `WHATSAPP_APP_SECRET` | Meta app secret, used to verify webhook signatures |
| `WHATSAPP_ACCESS_TOKEN` | Token for downloading media and sending replies |
| `WHATSAPP_PHONE_NUMBER_ID` | Sender phone-number ID |
| `WHATSAPP_ALLOW_UNSIGNED_LOCAL` | Accept unsigned webhooks when no app secret is set (local dev only) |

### Connecting a real WhatsApp number

1. Create an app in the [Meta Developer dashboard](https://developers.facebook.com/docs/whatsapp/cloud-api) and add the WhatsApp product.
2. Put the four `WHATSAPP_*` values in `backend/.env`.
3. Expose the backend publicly (for example `ngrok http 8000` or Cloudflare Tunnel).
4. Set the callback URL to `https://<your-domain>/api/webhook/whatsapp`, use your verify token, and subscribe to `messages`.

---

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/webhook/whatsapp` | Meta webhook handshake |
| `POST` | `/api/webhook/whatsapp` | Signed inbound WhatsApp events |
| `GET` | `/api/simulator/samples` | Bundled sample cars |
| `GET` / `DELETE` | `/api/simulator/messages` | Get or reset a simulator chat |
| `POST` | `/api/simulator/text` | Send text or a button press |
| `POST` | `/api/simulator/upload` | Upload a photo (or `sample_id`) with an optional mask |
| `POST` | `/api/simulator/webhook-test` | Fire a signed or unsigned test webhook |
| `GET` | `/api/jobs`, `/api/jobs/{id}` | Repair job history |
| `GET` / `PUT` | `/api/providers` | Provider status and runtime switch |
| `GET` | `/api/webhooks/events` | Inbound and outbound webhook log |
| `GET` | `/api/health` | Health check |

Interactive docs are at **http://localhost:8000/docs** while the backend is running.

---

## Project structure

```
.
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app & wiring
│   │   ├── config.py            # Settings from .env
│   │   ├── db.py                # SQLite: jobs, chats, sessions, webhook log
│   │   ├── security.py          # HMAC, SSRF guard, sanitisers
│   │   ├── routes/              # webhook, simulator, jobs
│   │   └── services/
│   │       ├── bot_orchestrator.py
│   │       ├── whatsapp_client.py
│   │       ├── image_utils.py
│   │       └── ai/              # provider router + Gemini/OpenAI/Qwen/Nemotron/Demo
│   ├── assets/samples/          # bundled before/after pairs
│   └── tests/
├── frontend/
│   └── src/
│       ├── App.tsx
│       ├── api/client.ts
│       └── components/          # WhatsAppSimulator, BeforeAfterSlider, DentMaskModal, ...
├── docs/hero.jpg
├── render.yaml              # Render deploy config
└── start.ps1
```

## Tests

```bash
cd backend
uv run pytest -v
```

The tests cover the API routes and the security helpers (signature check, SSRF guard, path safety).

---

> **Note:** Repair previews and cost estimates are AI-generated for illustration and are not a substitute for an inspection by a qualified body shop.
