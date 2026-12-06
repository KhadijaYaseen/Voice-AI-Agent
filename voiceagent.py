"""
Unified Multilingual Voice Agent — LiveKit + Groq + ElevenLabs
Features:
  1. Universal Auto-Language Detection & Mirroring
  2. Instant Barge-In / Interruption Handling
  3. Built-in Tools: Live Weather & Time
"""

import os
import ssl
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import aiohttp
import certifi
from dotenv import load_dotenv

os.environ.setdefault("SSL_CERT_FILE", certifi.where())

from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession, function_tool
from livekit.plugins import elevenlabs, groq, silero

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
ELEVEN_API_KEY = os.getenv("ELEVEN_API_KEY")

ELEVEN_MODEL = os.getenv("ELEVEN_MODEL", "eleven_flash_v2_5")
ELEVEN_VOICE_ID = os.getenv("ELEVEN_VOICE_ID")

# اہم تبدیلی: llama-3.3-70b-versatile 16 اگست 2026 کو Groq کی جانب سے بند کر دیا گیا ہے
# متبادل کے طور پر openai/gpt-oss-120b استعمال کریں
GROQ_LLM_MODEL = os.getenv("GROQ_LLM_MODEL", "openai/gpt-oss-120b")

if not GROQ_API_KEY:
    print("[WARNING] GROQ_API_KEY is not set in .env.")

if not ELEVEN_API_KEY:
    print("[WARNING] ELEVEN_API_KEY is not set in .env.")
elif not ELEVEN_API_KEY.startswith("sk_"):
    print("[WARNING] ElevenLabs API Key should start with 'sk_'.")

# -----------------------------------------------------------------------------
# System Prompt
# -----------------------------------------------------------------------------
SYSTEM_PROMPT = """You are Sana, a smart, friendly, and responsive real-time voice assistant.

CRITICAL RULES:
1. AUTOMATIC LANGUAGE MIRRORING:
   - Detect the language of the user's LATEST message and reply in that EXACT same language.
   - English → reply in English. Urdu → reply in natural Urdu (اردو script). Any other language → reply in that language.
   - Switch languages immediately when the user switches, without asking.

2. LIVE INTERRUPTIONS:
   - If the user interrupts with a new question, completely drop your previous unfinished response and answer ONLY the new question.

3. VOICE-FIRST FORMATTING:
   - Keep answers concise (1 to 3 short sentences). No markdown, bullet points, emojis, or special symbols.

4. TOOLS:
   - Call `get_weather` for weather questions. Call `get_time` for time/date questions.
   - Translate tool results into the language the user just spoke.
"""

# -----------------------------------------------------------------------------
# Tools
# -----------------------------------------------------------------------------
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "foggy", 48: "foggy", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 71: "light snow", 73: "snow",
    75: "heavy snow", 80: "rain showers", 81: "rain showers", 82: "heavy rain showers",
    95: "a thunderstorm", 96: "a thunderstorm with hail", 99: "a thunderstorm with hail",
}


@function_tool
async def get_weather(city: str) -> str:
    """Get current live weather for a city."""
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    connector = aiohttp.TCPConnector(ssl=ssl_context)
    timeout = aiohttp.ClientTimeout(total=8)

    try:
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as http:
            async with http.get(GEOCODE_URL, params={"name": city, "count": 1}) as r:
                geo = await r.json()
            results = geo.get("results") or []
            if not results:
                return f"Could not find weather data for city: {city}."
            place = results[0]
            params = {
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
            }
            async with http.get(WEATHER_URL, params=params) as r:
                data = await r.json()

        now = data["current"]
        condition = WEATHER_CODES.get(now["weather_code"], "unknown conditions")
        return (
            f"Weather in {place['name']}: {condition}, "
            f"temperature {round(now['temperature_2m'])}°C, "
            f"humidity {now['relative_humidity_2m']}%, "
            f"wind {round(now['wind_speed_10m'])} km/h."
        )
    except Exception:
        return "The weather service is temporarily unreachable."


@function_tool
async def get_time(timezone: str = "Asia/Karachi") -> str:
    """Get current date and time for a timezone."""
    try:
        now = datetime.now(ZoneInfo(timezone))
    except Exception:
        now = datetime.now(ZoneInfo("Asia/Karachi"))
        timezone = "Asia/Karachi"
    return now.strftime(f"Current time is %I:%M %p on %A, %d %B %Y ({timezone}).")


# -----------------------------------------------------------------------------
# Agent & Session
# -----------------------------------------------------------------------------
class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=SYSTEM_PROMPT,
            tools=[get_weather, get_time],
        )


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: agents.JobContext):
    tts_options: dict[str, Any] = {
        "model": ELEVEN_MODEL,
        "apply_text_normalization": "on",
    }
    if ELEVEN_VOICE_ID:
        tts_options["voice_id"] = ELEVEN_VOICE_ID

    vad_instance = silero.VAD.load(
        min_speech_duration=0.1,
        min_silence_duration=0.45,
    )

    session = AgentSession(
        vad=vad_instance,
        # اہم: language متعین نہ کریں، detect_language کو خودکار شناخت کرنے دیں
        stt=groq.STT(
            model="whisper-large-v3-turbo",
            detect_language=True,
        ),
        llm=groq.LLM(
            model=GROQ_LLM_MODEL,
            temperature=0.5,
            max_completion_tokens=800,
        ),
        tts=elevenlabs.TTS(**tts_options),
        allow_interruptions=True,
        min_interruption_duration=0.3,
        min_interruption_words=1,
        min_endpointing_delay=0.4,
    )

    await session.start(room=ctx.room, agent=Assistant())

    await session.generate_reply(
        instructions=(
            "Greet the user warmly in one short sentence as Sana. "
            "Let them know they can speak to you in any language."
        ),
        allow_interruptions=True,
    )


if __name__ == "__main__":
    agents.cli.run_app(server)