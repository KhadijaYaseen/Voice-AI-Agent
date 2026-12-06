# Multilingual Real-Time Voice AI Agent (Sana)

A real-time, low-latency conversational Voice AI Assistant built with **LiveKit Agents**, **Groq (Whisper STT + LLM)**, **ElevenLabs TTS**, and **Silero VAD**.

## Key Features

- **Automatic Language Detection & Mirroring:** Automatically detects the user's spoken language (e.g., English, Urdu) via `whisper-large-v3-turbo` and responds naturally in the same language.
- **Instant Barge-In / Interruptions:** Configured with Silero Voice Activity Detection (VAD) and low endpointing latency so users can interrupt the assistant mid-sentence.
- **Real-Time Function Calling Tools:**
  - `get_weather(city)` — Live weather lookup using Open-Meteo Geocoding and Forecast APIs.
  - `get_time(timezone)` — Current local date and time via `zoneinfo`.
- **Voice-First Output Formatting:** Concise 1–3 sentence spoken responses without markdown clutter.

## Tech Stack

- **Framework:** Python (`livekit-agents`)
- **Speech-to-Text (STT):** Groq (`whisper-large-v3-turbo` with auto language detection)
- **Large Language Model (LLM):** Groq (`openai/gpt-oss-120b`)
- **Text-to-Speech (TTS):** ElevenLabs (`eleven_flash_v2_5`)
- **Voice Activity Detection:** Silero VAD
- **Async HTTP & Utilities:** `aiohttp`, `certifi`, `python-dotenv`, `tzdata`

## Setup & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/KhadijaYaseen/Voice-AI-Agent.git
   cd Voice-AI-Agent
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your API keys:
   ```bash
   cp .env.example .env
   ```

5. **Run the Voice Agent:**
   ```bash
   python voiceagent.py dev
   ```

## Author

**Khadija Yaseen** — [GitHub](https://github.com/KhadijaYaseen) | [LinkedIn](https://linkedin.com/in/khadija-yaseen09)
