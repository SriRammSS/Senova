# Senova

**A real-time AI memory assistant for people with Alzheimer's and dementia.**

Senova watches your environment through a live camera and remembers where things are — so when you forget, you can just ask.

---

## What it does

Point a phone or laptop camera at your environment. Senova runs quietly in the background, detecting objects, reading labels, and building a searchable memory of everything it sees.

When you forget where something is, ask in plain English:

> *"Where did I leave my water bottle?"*
> *"Have you seen my keys?"*
> *"Where is my medicine?"*

Senova answers naturally: *"Right now I can see your orange water bottle on the desk next to your laptop."*

No keywords. No forms. No searching. Just ask.

---

## How it works

### Capture pipeline (always-on)

Every few seconds, a frame from the camera is processed through a multi-stage vision pipeline running entirely on-device (Apple Silicon MPS):

- **Florence-2** (Microsoft) — object detection, dense region captioning, and full-frame OCR
- **YOLOv8** — complementary detection for food, clothing, and everyday items Florence misses
- **EasyOCR** — per-crop text extraction to read brand names and product labels
- **CLIP** — visual embeddings (512-dim) per detected object crop, stored in Supabase with pgvector
- **all-MiniLM-L6-v2** — semantic text embeddings (384-dim) of each object's attribute description, stored in the existing metadata column — no extra schema needed

Detected objects are tracked across frames. Each track accumulates observations, colour votes, OCR text, and a blended visual embedding over time.

### Query pipeline (on-demand)

When a question arrives, three search passes run in parallel:

1. **CLIP image ANN search** — finds visually similar object tracks via pgvector cosine similarity
2. **Semantic text search** — matches the meaning of the query against stored attribute descriptions using MiniLM embeddings
3. **Keyword search** — exact token match against OCR text and attribute text (catches brand names like "BaByliss", "Timberland", "Bueno" that CLIP can't bridge visually)

Results are merged and re-ranked by recency and observation count. The most recently seen track always wins among close scores.

The top results — plus the **live current camera frame** — are sent to Claude (Anthropic), which generates a plain-English spoken answer grounded in what the camera sees right now.

---

## Architecture

```
Phone / Laptop Camera
        │
        ▼
  FastAPI Backend  (port 8000)
  ├── Florence-2 + YOLO  →  object detection
  ├── EasyOCR            →  label / brand reading
  ├── CLIP               →  visual embeddings
  ├── all-MiniLM-L6-v2   →  semantic text embeddings
  ├── Supabase + pgvector →  persistent object memory
  └── Claude API          →  natural language answer
        │
        ▼
  React + Vite Frontend  (port 5175)
  ├── Live camera feed (iPhone Continuity Camera supported)
  ├── Voice input / output (Web Speech API)
  └── Streaming SSE responses
```

---

## Setup

### Prerequisites

- Python 3.10+
- Node.js 18+
- A [Supabase](https://supabase.com/) project with `pgvector` enabled
- An [Anthropic API key](https://console.anthropic.com/)
- Apple Silicon recommended (Florence-2 runs on MPS); CPU fallback works but is slower

### Backend

```bash
cd backend
pip install -r requirements.txt
cp .env.example .env   # fill in your keys
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5175` and grant camera access.

For iPhone Continuity Camera: open in Safari on macOS, enable in **Settings → AirPlay & Handoff**.

---

## Repo structure

```
Senova/
├── backend/
│   ├── main.py                   # FastAPI app, SSE streaming, frame ingestion
│   ├── services/
│   │   ├── florence2.py          # Florence-2 detection, captioning, OCR
│   │   ├── object_memory.py      # Indexing pipeline, track lifecycle
│   │   ├── object_search.py      # Multi-pass retrieval with recency ranking
│   │   ├── clip.py               # CLIP visual embeddings
│   │   ├── text_embeddings.py    # MiniLM semantic text embeddings
│   │   ├── vision.py             # Claude integration, live frame injection
│   │   ├── storage.py            # Supabase client
│   │   └── ...
│   └── requirements.txt
├── frontend/
│   ├── src/components/
│   │   ├── LiveFeed.jsx          # Camera feed, frame upload, darkness gate
│   │   ├── ChatPanel.jsx         # Conversation UI
│   │   └── ...
│   └── vite.config.js
└── README.md
```

---

## Built with

Python · FastAPI · React · Vite · Florence-2 · YOLOv8 · CLIP · Claude (Anthropic) · EasyOCR · sentence-transformers · Supabase · pgvector · Apple Silicon MPS · iPhone Continuity Camera
