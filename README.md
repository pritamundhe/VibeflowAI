# VibeflowAI

**A conversational AI engine that reads your mood and curates a personalized Spotify playlist in real time.**

VibeflowAI conducts a short, natural conversation — powered by GPT-4o — to understand how you feel right now. It then runs that emotional profile through a Scikit-learn KNN classifier and uses the Spotify Web API to assemble a set of tracks that perfectly match your current state of mind.

---

## Table of Contents

- [Screenshots](#screenshots)
- [System Architecture](#system-architecture)
- [How It Works](#how-it-works)
- [Features](#features)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Backend Setup](#backend-setup)
  - [Frontend Setup](#frontend-setup)
  - [Spotify Developer Setup](#spotify-developer-setup)
- [Environment Variables](#environment-variables)
- [API Reference](#api-reference)
- [Mood Profile Schema](#mood-profile-schema)
- [Machine Learning — KNN Classifier](#machine-learning--knn-classifier)
- [Technical Notes](#technical-notes)
- [License](#license)

---

## Screenshots

### Chat Interface

The chat interface provides a seamless natural-language conversation. VibeflowAI asks warm, empathetic follow-up questions across 6–10 exchanges to build a complete emotional profile before surfacing recommendations.

![Chat Interface](assets/chat_ui.png)

---

### Mood Dashboard and Recommendations

After the conversation completes, the dashboard visualizes the computed energy and stress metrics and presents playable Spotify track cards with 30-second audio previews.

![Mood Dashboard](assets/dashboard_ui.png)

---

## System Architecture

![System Architecture Diagram](assets/system_architecture.png)

The diagram above shows the full data flow. The React/TypeScript frontend communicates exclusively with the FastAPI backend over a REST API. The backend orchestrates three external services: OpenAI GPT-4o for conversation and mood extraction, a locally trained Scikit-learn KNN classifier for mood enrichment, and the Spotify Web API for track retrieval. Completed sessions are persisted asynchronously to MongoDB via the Motor async driver.

### Data Flow

```
User Message
     |
     v
FastAPI  /api/chat
     |
     v
OpenAI GPT-4o  (conversation + JSON mood profile extraction)
     |
     v (when conversation is complete)
KNN Classifier  (enriches / validates the mood profile)
     |
     v
MongoDB  (async session persistence)
     |
     v (on /api/recommendations request)
Spotify Web API  (genre + keyword search -> track list)
     |
     v
JSON Response  ->  React Dashboard
```

---

## How It Works

### Step 1 — Conversation

The system prompt instructs GPT-4o to act as a warm, emotionally intelligent companion. It asks one question at a time, covering mood, energy level, current activity, music taste, and desired emotional outcome. The conversation typically lasts 6–10 exchanges.

### Step 2 — Mood Profile Extraction

When the AI determines it has collected sufficient information, it appends a structured `[ANALYSIS_COMPLETE]` marker followed by a JSON mood profile to its response. The backend parses this marker, strips it from the visible reply, and retains the JSON object.

### Step 3 — ML Enrichment

The extracted profile (energy level, stress level, sentiment) is fed into a KNN classifier trained on 30 hand-labeled data points mapping those three features to 15 distinct vibe labels (e.g., `melancholic`, `pump-up`, `focused`, `dreamy`). If the GPT confidence score is below 0.7, the classifier overrides the genre and tempo selections. The final confidence score is the average of the GPT and ML scores.

### Step 4 — Spotify Track Retrieval

The enriched profile drives a Spotify API search. If the AI captured an explicit artist or sub-genre keyword from the user (e.g., `"Hans Zimmer"` or `"lofi beats to study to"`), that keyword is used directly. Otherwise, the system constructs a genre-based query from the top 2 seed genres. Results are shuffled to ensure variety across sessions.

### Step 5 — Dashboard Rendering

The frontend polls for the recommendation payload and renders a grid of track cards, each displaying the album artwork, track name, artist, playback duration, and an embedded 30-second audio preview where Spotify provides a preview URL.

---

## Features

| Feature | Description |
|---|---|
| Natural Conversation | GPT-4o conducts a single-question-at-a-time dialog that feels human, not clinical |
| Emotional Intelligence | Detects mood from implicit conversational cues, not only direct answers |
| ML Mood Validation | KNN classifier cross-checks and enriches the GPT-derived mood profile |
| Spotify Integration | Live track search using genre seeds, keywords, and audio feature targets |
| 30-Second Audio Previews | In-page playback of Spotify preview clips where available |
| Mood Analytics | Visual display of energy level, stress level, vibe label, and emotional summary |
| Session Persistence | Conversation history and mood profiles stored in MongoDB for future reference |
| Playlist Metadata | Auto-generated playlist title and description keyed to the user's detected vibe |

---

## Technology Stack

| Layer | Technology | Version |
|---|---|---|
| Backend Framework | FastAPI | >= 0.111.0 |
| Runtime | Python | 3.10+ |
| ASGI Server | Uvicorn | >= 0.29.0 |
| AI Conversation | OpenAI GPT-4o | >= 1.30.1 |
| ML Classification | Scikit-learn (KNN) | >= 1.5.0 |
| Numerical Computation | NumPy | >= 2.0.0 |
| Music API Client | Spotipy | >= 2.23.0 |
| Database Driver | Motor (async MongoDB) | >= 3.4.0 |
| Database | MongoDB | Any Atlas or local |
| Data Validation | Pydantic | >= 2.7.1 |
| Frontend Framework | React 19 + TypeScript | Vite 8 |
| Animations | Framer Motion | >= 12 |
| Icons | Lucide React | >= 1.17 |
| Environment Config | python-dotenv | >= 1.0.1 |

---

## Project Structure

```
VibeflowAI/
|
+-- backend/
|   +-- main.py              # FastAPI application, routing, lifespan management
|   +-- chat.py              # GPT-4o conversation engine and mood profile parser
|   +-- mood_analyzer.py     # Scikit-learn KNN classifier (15 vibe labels)
|   +-- spotify.py           # Spotify Web API integration via Spotipy
|   +-- database.py          # MongoDB connection and session persistence (Motor)
|   +-- models.py            # Pydantic request/response schemas
|   +-- requirements.txt     # Python dependencies
|   +-- .env                 # Local environment variables (not committed)
|
+-- frontend/
|   +-- src/
|   |   +-- App.tsx          # Root component, routing, session state
|   |   +-- components/
|   |   |   +-- Landing.tsx  # Landing / welcome screen
|   |   |   +-- Chat.tsx     # Conversation interface
|   |   |   +-- Analysis.tsx # Analysis in-progress screen
|   |   |   +-- Dashboard.tsx# Mood metrics + Spotify track grid
|   |   +-- api/             # API client functions
|   |   +-- types/           # TypeScript interfaces
|   |   +-- index.css        # Global styles
|   +-- index.html
|   +-- vite.config.ts
|   +-- package.json
|
+-- assets/
|   +-- chat_ui.png          # Chat interface screenshot
|   +-- dashboard_ui.png     # Dashboard screenshot
|   +-- system_architecture.png
|
+-- test_api.py              # Manual API test script
+-- README.md
```

---

## Getting Started

### Prerequisites

- Python 3.10 or higher
- Node.js 18 or higher and npm
- A MongoDB instance (MongoDB Atlas free tier works)
- An OpenAI API key (GPT-4o access required)
- A Spotify Developer application

---

### Backend Setup

**1. Clone the repository**

```bash
git clone https://github.com/pritamundhe/VibeflowAI.git
cd VibeflowAI
```

**2. Create and activate a virtual environment**

```bash
cd backend
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

**3. Install Python dependencies**

```bash
pip install -r requirements.txt
```

**4. Configure environment variables**

Copy the example below into `backend/.env` and fill in your credentials:

```env
OPENAI_API_KEY=sk-...
MONGODB_URI=mongodb+srv://user:password@cluster.mongodb.net/vibeflow
SPOTIFY_CLIENT_ID=your_spotify_client_id
SPOTIFY_CLIENT_SECRET=your_spotify_client_secret
SPOTIFY_REDIRECT_URI=http://localhost:8000/callback
```

**5. Start the backend server**

```bash
python main.py
```

The API server will be available at `http://localhost:8000`.  
Interactive API documentation (Swagger UI) is available at `http://localhost:8000/docs`.

---

### Frontend Setup

**1. Install Node dependencies**

```bash
cd frontend
npm install
```

**2. Start the development server**

```bash
npm run dev
```

The frontend will be available at `http://localhost:5173` by default.

**3. Build for production**

```bash
npm run build
```

The compiled output is placed in `frontend/dist/`.

---

### Spotify Developer Setup

The application uses the Spotify Client Credentials flow, which means no end-user Spotify login is required to fetch track recommendations.

1. Go to the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard).
2. Click **Create app**.
3. Set the **Redirect URI** to `http://localhost:8000/callback`.
4. Enable the **Web API** scope.
5. Copy the **Client ID** and **Client Secret** into your `backend/.env` file.

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | Yes | OpenAI secret key with GPT-4o access |
| `MONGODB_URI` | Yes | MongoDB connection string (Atlas or local) |
| `SPOTIFY_CLIENT_ID` | Yes | Spotify application Client ID |
| `SPOTIFY_CLIENT_SECRET` | Yes | Spotify application Client Secret |
| `SPOTIFY_REDIRECT_URI` | No | OAuth callback URI (defaults to localhost) |

---

## API Reference

All endpoints are served by the FastAPI backend running on port 8000.

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/session/new` | Initialize a new chat session; returns `session_id` and the AI opening message |
| `POST` | `/api/chat` | Send a user message and receive the AI reply; returns completion flag and mood profile when conversation ends |
| `GET` | `/api/recommendations/{session_id}` | Retrieve the Spotify track list and playlist metadata for a completed session |
| `GET` | `/api/mood/{session_id}` | Retrieve the enriched mood profile for a given session |
| `GET` | `/callback` | Spotify OAuth redirect handler |
| `GET` | `/health` | Service health check |

### POST /api/session/new

**Response**

```json
{
  "session_id": "3f7a1c2b-...",
  "message": "Hey there! I'm VibeflowAI — think of me as your personal music therapist. What's going on with you today?"
}
```

### POST /api/chat

**Request Body**

```json
{
  "session_id": "3f7a1c2b-...",
  "message": "I've been feeling a bit low energy and nostalgic today."
}
```

**Response (mid-conversation)**

```json
{
  "session_id": "3f7a1c2b-...",
  "reply": "That sounds like a reflective kind of day. Is there something specific that's been on your mind, or is it more of a general feeling?",
  "is_complete": false,
  "mood_profile": null
}
```

**Response (conversation complete)**

```json
{
  "session_id": "3f7a1c2b-...",
  "reply": "Alright, I think I've got a really good sense of your vibe right now. Let me put together something perfect for you...",
  "is_complete": true,
  "mood_profile": { ... }
}
```

### GET /api/recommendations/{session_id}

**Response**

```json
{
  "mood_profile": { ... },
  "playlist_title": "Beautiful Sadness",
  "playlist_description": "Curated for your melancholic mood ...",
  "tracks": [
    {
      "id": "4iV5W9uYEdYUVa79Axb7Rh",
      "name": "Skinny Love",
      "artist": "Bon Iver",
      "album": "For Emma, Forever Ago",
      "preview_url": "https://p.scdn.co/mp3-preview/...",
      "external_url": "https://open.spotify.com/track/...",
      "image_url": "https://i.scdn.co/image/...",
      "duration_ms": 214000,
      "popularity": 72
    }
  ]
}
```

---

## Mood Profile Schema

The following JSON object is produced at the end of each conversation and stored per session.

```json
{
  "primary_mood": "melancholic",
  "secondary_mood": "introspective",
  "energy_level": 3,
  "stress_level": 6,
  "sentiment": "negative",
  "activity": "late-night studying",
  "preferred_genres": ["indie", "folk", "piano"],
  "preferred_tempo": "slow",
  "recommended_vibe": "Beautiful Sadness",
  "emotional_state_summary": "Feeling quietly overwhelmed but finding beauty in the stillness.",
  "search_keywords": "bon iver sad indie folk",
  "confidence_score": 0.87
}
```

| Field | Type | Description |
|---|---|---|
| `primary_mood` | string | One evocative word describing the dominant emotion |
| `secondary_mood` | string | Supporting or underlying emotion |
| `energy_level` | integer (1–10) | Physical and mental energy level |
| `stress_level` | integer (1–10) | Perceived stress or tension |
| `sentiment` | string | `"positive"`, `"negative"`, or `"neutral"` |
| `activity` | string | What the user is currently doing |
| `preferred_genres` | string[] | 2–4 genre labels |
| `preferred_tempo` | string | `"slow"`, `"mid"`, `"upbeat"`, or `"high-energy"` |
| `recommended_vibe` | string | Evocative label for the playlist feel |
| `emotional_state_summary` | string | 1–2 sentence emotional summary |
| `search_keywords` | string | Direct Spotify search query string |
| `confidence_score` | float (0.0–1.0) | Averaged GPT + ML confidence rating |

---

## Machine Learning — KNN Classifier

The `MoodClassifier` in `backend/mood_analyzer.py` is a K-Nearest Neighbors (k=3, Euclidean distance) model trained on 30 manually labeled data points.

### Feature Space

Each training sample is represented as a three-dimensional vector:

```
[ energy_level (1–10),  stress_level (1–10),  sentiment_score (-1, 0, 1) ]
```

Sentiment is encoded as: `positive = 1`, `neutral = 0`, `negative = -1`.

### Vibe Labels

The classifier maps feature vectors to one of 15 vibe labels:

| Vibe | Typical Feature Region |
|---|---|
| `pump-up` | High energy, low stress, positive sentiment |
| `euphoric` | Very high energy, very low stress, positive |
| `feel-good` | Moderate-high energy, positive |
| `chill-happy` | Moderate energy, low stress, positive |
| `serene` | Low energy, low stress, positive |
| `dreamy` | Very low energy, very low stress, any |
| `mellow` | Low energy, low stress, neutral |
| `introspective` | Moderate energy, moderate stress, neutral |
| `melancholic` | Low energy, high stress, negative |
| `somber` | Moderate energy, high stress, negative |
| `angsty` | High energy, high stress, negative |
| `intense` | Very high energy, very high stress, negative |
| `focused` | Moderate energy, moderate-high stress, neutral |
| `balanced` | Moderate energy, moderate stress, neutral/positive |
| `lonely` | Low energy, moderate stress, negative |

### Confidence Calculation

```
ML Confidence = max(0.5, 1.0 - (avg_knn_distance / 15.0))
Final Score   = (GPT Confidence + ML Confidence) / 2
```

If the GPT confidence score is below 0.7, the ML-predicted genres and tempo override the GPT selections to improve recommendation accuracy.

---

## Technical Notes

- **Authentication**: The application uses Spotify Client Credentials flow. No end-user Spotify login is required for track recommendations.
- **Session Storage**: Sessions are maintained in-memory (`dict`) during runtime for low-latency access, and are asynchronously persisted to MongoDB when a valid `MONGODB_URI` is configured.
- **CORS**: The backend is configured with open CORS (`allow_origins=["*"]`) for local development. Restrict this to your frontend domain in production.
- **Frontend Serving**: In production, the FastAPI backend can serve the compiled React frontend from the `frontend/dist/` directory via `StaticFiles`.
- **Spotify Preview URLs**: Approximately 30% of Spotify tracks do not have preview URLs due to rights restrictions. The frontend handles missing URLs gracefully.
- **Rate Limiting**: The Spotify Client Credentials token is automatically refreshed by Spotipy. No manual token management is required.

---

## License

This project is licensed under the MIT License.

```
MIT License

Copyright (c) 2026 Pritam Undhe

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
