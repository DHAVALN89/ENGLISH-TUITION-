import os
import base64
from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

PORT = int(os.getenv("PORT", "8011"))

# Set ORG_API_KEY in your environment for team security (change default before production)
ORG_API_KEY = os.getenv("ORG_API_KEY", "change-me-org-secret-2026")

# Customize this style guide for your organization's brand voice, product names, and rules
COMPANY_STYLE_RULES = """
- Always maintain a respectful, solution-oriented, and accountable corporate voice.
- Lead with the key action, decision, or deadline first (BLUF - Bottom Line Up Front).
- Avoid slang, SMS abbreviations (e.g., 'pls', 'u', 'thx', 'asap' -> use 'please', 'you', 'thank you', 'at your earliest convenience').
- Avoid passive-aggressive phrasing (e.g., replace 'As per my last email' with 'Following up on our earlier note').
- Keep sentences clear, active, and concise for busy executives and clients.
""".strip()

app = FastAPI(
    title="English Tuition - Organization Edition (v3)",
    description=(
        "Enterprise-ready AI writing & communication coach: grammar, spelling, "
        "Executive/Diplomatic tones, 1-10 Communication Score, Company Style Guide, "
        "multi-language support, draft generator, and TTS pronunciation."
    ),
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

client = genai.Client(api_key=api_key)


def verify_org_key(x_org_key: str | None = Header(default=None)):
    """Protects team endpoints with a shared organization API key."""
    if not x_org_key or x_org_key != ORG_API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing X-Org-Key header.",
        )


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw text typed by the employee")
    target_language: str = Field(
        default="English",
        description="Target language for correction and rewrites (e.g., English, Hindi, Marathi, Spanish, French)",
    )
    audience: str = Field(
        default="General Workplace",
        description="Intended audience (e.g., 'CEO / Leadership', 'External Client', 'Internal Team', 'HR')",
    )
    include_audio: bool = Field(
        default=False,
        description="Set true to return base64 WAV pronunciation audio for corrected_text",
    )
    voice_name: str = Field(
        default="Kore",
        description="Gemini TTS voice name (Kore, Puck, Charon, Fenrir, Aoede)",
    )


class OrgKeyboardResponse(BaseModel):
    detected_language: str = Field(description="Language detected in the user's input")
    target_language: str = Field(description="Language used for corrections and rewrites")
    corrected_text: str = Field(description="Grammar and spelling fixed while preserving original intent")
    has_issues: bool = Field(description="True if spelling, grammar, clarity, or tone issues were found")
    issues_summary: list[str] = Field(
        default_factory=list,
        description="Brief notes on spelling, grammar, or style-guide fixes made",
    )
    communication_score: int = Field(
        ge=1,
        le=10,
        description="Professional communication clarity & impact score (1-10) for the original draft",
    )
    coaching_tip: str = Field(
        description="One concise, actionable coaching tip to improve the writer's communication skill"
    )
    executive_tone: str = Field(
        description="Concise, high-impact, decision-oriented rewrite suitable for senior leadership"
    )
    diplomatic_tone: str = Field(
        description="Tactful, empathetic, client-safe rewrite ideal for pushback, delays, or sensitive topics"
    )
    professional_tone: str = Field(
        description="Polite, polished, standard business rewrite"
    )
    casual_tone: str = Field(
        description="Warm, natural, respectful rewrite for internal team chat"
    )
    concise_draft: str = Field(
        description="Short, direct message for quick replies"
    )
    audio_base64: str | None = Field(
        default=None,
        description="Base64-encoded WAV audio of corrected_text when include_audio=true",
    )


class DraftRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Short bullet or idea to expand into a full message")
    target_language: str = Field(default="English", description="Language for the generated drafts")
    audience: str = Field(default="External Client", description="Target audience for the message")


class OrgDraftResponse(BaseModel):
    executive_draft: str = Field(description="Brief, structured draft for leadership")
    client_ready_draft: str = Field(description="Polished, courteous draft for external clients")
    diplomatic_draft: str = Field(description="Tactful draft for handling delays, declines, or sensitive updates")
    short_draft: str = Field(description="Quick 1-2 sentence reply")


class SpeakRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to convert to pronunciation audio")
    voice_name: str = Field(default="Kore", description="Gemini TTS voice name")


def synthesize_speech_base64(text: str, voice_name: str = "Kore") -> str | None:
    try:
        tts_response = client.models.generate_content(
            model="gemini-2.5-flash-preview-tts",
            contents=f"Read clearly at a natural professional pace: {text}",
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
        part = tts_response.candidates[0].content.parts[0]
        if part.inline_data and part.inline_data.data:
            return base64.b64encode(part.inline_data.data).decode("utf-8")
    except Exception:
        return None
    return None


@app.get("/")
async def health_check():
    return {
        "status": "ok",
        "app": "English Tuition - Organization Edition v3",
        "port": PORT,
        "auth_required": "X-Org-Key header on POST endpoints",
    }


@app.post(
    "/analyze",
    response_model=OrgKeyboardResponse,
    dependencies=[Depends(verify_org_key)],
)
async def analyze_text(payload: AnalyzeRequest):
    raw_text = payload.text.strip()
    if not raw_text:
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    prompt = (
        "You are 'English Tuition (Organization Edition)', an executive communication coach "
        "and corporate writing assistant embedded in a mobile keyboard.\n\n"
        f"Company Style Rules:\n{COMPANY_STYLE_RULES}\n\n"
        f"Target Language: {payload.target_language}\n"
        f"Audience: {payload.audience}\n\n"
        "Tasks:\n"
        "1. Detect `detected_language` from the input.\n"
        f"2. Translate if needed and fix all spelling, grammar, and punctuation in `{payload.target_language}` inside `corrected_text`.\n"
        "3. Score the ORIGINAL draft's professional clarity, politeness, and impact from 1 to 10 in `communication_score`.\n"
        "4. Provide one actionable `coaching_tip` (max 15 words) that teaches the employee how to write stronger messages.\n"
        "5. List brief grammar/style fixes in `issues_summary`.\n"
        f"6. Provide `executive_tone`, `diplomatic_tone`, `professional_tone`, `casual_tone`, and `concise_draft` in `{payload.target_language}` following the Company Style Rules.\n\n"
        f"Employee Draft: {raw_text}"
    )

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=OrgKeyboardResponse,
                temperature=0.25,
            ),
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini API error: {exc}") from exc

    if not response.text:
        raise HTTPException(status_code=502, detail="Empty response from Gemini model.")

    result = OrgKeyboardResponse.model_validate_json(response.text)

    if payload.include_audio:
        result.audio_base64 = synthesize_speech_base64(
            result.corrected_text, payload.voice_name
        )

    return result


@app.post(
    "/draft",
    response_model=OrgDraftResponse,
    dependencies=[Depends(verify_org_key)],
)
async def create_draft(payload: DraftRequest):
    idea = payload.prompt.strip()
    if not idea:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    prompt = (
        "You are 'English Tuition (Organization Edition)', a corporate message drafter.\n\n"
        f"Company Style Rules:\n{COMPANY_STYLE_RULES}\n\n"
        f"Target Language: {payload.target_language}\n"
        f"Audience: {payload.audience}\n\n"
        "Expand the employee's short note into four ready-to-send workplace drafts: "
        "`executive_draft`, `client_ready_draft`, `diplomatic_draft`, and `short_draft`.\n\n"
        f"Employee Note: {idea}"
    )

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=OrgDraftResponse,
                temperature=0.35,
            ),
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini API error: {exc}") from exc

    if not response.text:
        raise HTTPException(status_code=502, detail="Empty response from Gemini model.")

    return OrgDraftResponse.model_validate_json(response.text)


@app.post("/speak", dependencies=[Depends(verify_org_key)])
async def speak_text(payload: SpeakRequest):
    clean_text = payload.text.strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    audio_b64 = synthesize_speech_base64(clean_text, payload.voice_name)
    if not audio_b64:
        raise HTTPException(status_code=502, detail="Audio generation failed.")

    return {
        "text": clean_text,
        "voice": payload.voice_name,
        "mime_type": "audio/wav",
        "audio_base64": audio_b64,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("English_tuition_org_v3:app", host="0.0.0.0", port=PORT, reload=True)
