import os
import base64
from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

PORT = int(os.getenv("PORT", "8011"))
ORG_API_KEY = os.getenv("ORG_API_KEY", "change-me-org-secret-2026")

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
        "Enterprise-ready AI writing & communication coach with built-in mobile web UI: "
        "grammar, spelling, Executive/Diplomatic tones, 1-10 Communication Score, "
        "Company Style Guide, multi-language support, draft generator, and TTS pronunciation."
    ),
    version="3.1.0",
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
    target_language: str = Field(default="English")
    audience: str = Field(default="General Workplace")
    include_audio: bool = Field(default=False)
    voice_name: str = Field(default="Kore")


class OrgKeyboardResponse(BaseModel):
    detected_language: str
    target_language: str
    corrected_text: str
    has_issues: bool
    issues_summary: list[str] = Field(default_factory=list)
    communication_score: int = Field(ge=1, le=10)
    coaching_tip: str
    executive_tone: str
    diplomatic_tone: str
    professional_tone: str
    casual_tone: str
    concise_draft: str
    audio_base64: str | None = None


class DraftRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    target_language: str = Field(default="English")
    audience: str = Field(default="External Client")


class OrgDraftResponse(BaseModel):
    executive_draft: str
    client_ready_draft: str
    diplomatic_draft: str
    short_draft: str


class SpeakRequest(BaseModel):
    text: str = Field(..., min_length=1)
    voice_name: str = Field(default="Kore")


def synthesize_speech_base64(text: str, voice_name: str = "Kore") -> str | None:
    try:
        tts_response = client.models.generate_content(
            model="gemini-3.5-flash-lite-preview-tts",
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


WEB_APP_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>English Tuition — Organization Writing Coach</title>
  <style>
    * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { margin: 0; background: #f4f6f9; color: #1e293b; padding: 16px; }
    .container { max-width: 720px; margin: 0 auto; }
    .header { background: #ffffff; padding: 18px 20px; border-radius: 14px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); margin-bottom: 14px; }
    .header h1 { margin: 0; font-size: 20px; color: #0f172a; }
    .header p { margin: 4px 0 0; font-size: 13px; color: #64748b; }
    .card { background: #ffffff; padding: 16px; border-radius: 14px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); margin-bottom: 14px; }
    .row { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }
    .field { flex: 1; min-width: 140px; }
    label { display: block; font-size: 12px; font-weight: 600; color: #475569; margin-bottom: 4px; }
    input, select, textarea { width: 100%; padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 10px; font-size: 14px; background: #f8fafc; color: #0f172a; }
    textarea { min-height: 110px; resize: vertical; }
    .actions { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 10px; }
    button { border: none; border-radius: 10px; padding: 11px 16px; font-size: 14px; font-weight: 600; cursor: pointer; }
    .btn-primary { background: #2563eb; color: #ffffff; flex: 1; }
    .btn-secondary { background: #0f766e; color: #ffffff; flex: 1; }
    .btn-mic { background: #e2e8f0; color: #0f172a; }
    .btn-small { background: #e2e8f0; color: #0f172a; padding: 6px 10px; font-size: 12px; border-radius: 8px; }
    .btn-small:hover { background: #cbd5e1; }
    .score-box { display: flex; align-items: center; justify-content: space-between; background: #eff6ff; border: 1px solid #bfdbfe; padding: 12px 14px; border-radius: 12px; margin-bottom: 12px; }
    .score-badge { font-size: 18px; font-weight: 700; color: #1d4ed8; }
    .tip { font-size: 13px; color: #1e3a8a; margin-top: 4px; }
    .result-card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: 12px 14px; margin-bottom: 10px; }
    .result-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
    .result-title { font-size: 13px; font-weight: 700; color: #334155; text-transform: uppercase; letter-spacing: 0.4px; }
    .result-text { font-size: 15px; line-height: 1.5; color: #0f172a; white-space: pre-wrap; }
    .status { font-size: 13px; color: #dc2626; margin-top: 8px; }
    .hidden { display: none; }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <h1>English Tuition — Writing Coach</h1>
      <p>Grammar, Spelling, Executive &amp; Diplomatic Tones, Drafts &amp; Pronunciation</p>
    </div>

    <div class="card">
      <div class="row">
        <div class="field">
          <label for="orgKey">Team Access Key (X-Org-Key)</label>
          <input id="orgKey" type="password" placeholder="Enter organization key" />
        </div>
        <div class="field">
          <label for="language">Target Language</label>
          <select id="language">
            <option value="English">English</option>
            <option value="Hindi">Hindi</option>
            <option value="Marathi">Marathi</option>
            <option value="Spanish">Spanish</option>
            <option value="French">French</option>
          </select>
        </div>
        <div class="field">
          <label for="audience">Audience</label>
          <select id="audience">
            <option value="General Workplace">General Workplace</option>
            <option value="External Client">External Client</option>
            <option value="CEO / Leadership">CEO / Leadership</option>
            <option value="Internal Team">Internal Team</option>
            <option value="HR">HR</option>
          </select>
        </div>
      </div>

      <label for="inputText">Type or speak your message / short draft idea</label>
      <textarea id="inputText" placeholder="Example: u didnt send the report yet pls send asap"></textarea>

      <div class="actions">
        <button class="btn-mic" id="btnMic" onclick="startVoice()">🎤 Speak</button>
        <button class="btn-primary" id="btnAnalyze" onclick="runAnalyze()">✨ Check &amp; Rewrite</button>
        <button class="btn-secondary" id="btnDraft" onclick="runDraft()">📝 Create Draft</button>
      </div>
      <div id="statusMsg" class="status"></div>
    </div>

    <div id="resultsContainer" class="card hidden"></div>
  </div>

  <script>
    const orgKeyInput = document.getElementById("orgKey");
    orgKeyInput.value = localStorage.getItem("english_tuition_org_key") || "change-me-org-secret-2026";
    orgKeyInput.addEventListener("change", () => {
      localStorage.setItem("english_tuition_org_key", orgKeyInput.value.trim());
    });

    function setStatus(msg) {
      document.getElementById("statusMsg").textContent = msg;
    }

    function copyText(text, btn) {
      navigator.clipboard.writeText(text).then(() => {
        const old = btn.textContent;
        btn.textContent = "✅ Copied";
        setTimeout(() => (btn.textContent = old), 1200);
      });
    }

    function speakText(text) {
      if (!("speechSynthesis" in window)) return;
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      const lang = document.getElementById("language").value;
      const map = { English: "en-IN", Hindi: "hi-IN", Marathi: "mr-IN", Spanish: "es-ES", French: "fr-FR" };
      utter.lang = map[lang] || "en-US";
      window.speechSynthesis.speak(utter);
    }

    function startVoice() {
      const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SpeechRecognition) {
        setStatus("Voice typing is not supported in this browser. Try Chrome.");
        return;
      }
      const recognition = new SpeechRecognition();
      const lang = document.getElementById("language").value;
      const map = { English: "en-IN", Hindi: "hi-IN", Marathi: "mr-IN", Spanish: "es-ES", French: "fr-FR" };
      recognition.lang = map[lang] || "en-IN";
      document.getElementById("btnMic").textContent = "🔴 Listening...";
      recognition.onresult = (e) => {
        const transcript = e.results[0][0].transcript;
        const box = document.getElementById("inputText");
        box.value = (box.value ? box.value + " " : "") + transcript;
      };
      recognition.onend = () => { document.getElementById("btnMic").textContent = "🎤 Speak"; };
      recognition.onerror = () => { document.getElementById("btnMic").textContent = "🎤 Speak"; };
      recognition.start();
    }

    function buildCard(title, text) {
      const safe = text.replace(/`/g, "\`").replace(/\$/g, "\$");
      const div = document.createElement("div");
      div.className = "result-card";
      div.innerHTML = `
        <div class="result-top">
          <span class="result-title">${title}</span>
          <div>
            <button class="btn-small" onclick="speakText(this.dataset.txt)">🔊 Listen</button>
            <button class="btn-small" onclick="copyText(this.dataset.txt, this)">📋 Copy</button>
          </div>
        </div>
        <div class="result-text"></div>
      `;
      div.querySelector(".result-text").textContent = text;
      div.querySelectorAll("button").forEach(b => b.dataset.txt = text);
      return div;
    }

    async function runAnalyze() {
      const text = document.getElementById("inputText").value.trim();
      if (!text) return setStatus("Please type or speak a message first.");
      setStatus("Analyzing...");
      localStorage.setItem("english_tuition_org_key", orgKeyInput.value.trim());

      try {
        const res = await fetch("/analyze", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Org-Key": orgKeyInput.value.trim()
          },
          body: JSON.stringify({
            text,
            target_language: document.getElementById("language").value,
            audience: document.getElementById("audience").value
          })
        });
        const data = await res.json();
        if (!res.ok) return setStatus("Error: " + (data.detail || res.statusText));

        setStatus("");
        const container = document.getElementById("resultsContainer");
        container.innerHTML = "";
        container.classList.remove("hidden");

        const scoreDiv = document.createElement("div");
        scoreDiv.className = "score-box";
        scoreDiv.innerHTML = `
          <div>
            <div class="score-badge">Communication Score: ${data.communication_score}/10</div>
            <div class="tip">💡 ${data.coaching_tip}</div>
          </div>
        `;
        container.appendChild(scoreDiv);

        container.appendChild(buildCard("Corrected Text", data.corrected_text));
        container.appendChild(buildCard("Executive Tone", data.executive_tone));
        container.appendChild(buildCard("Diplomatic Tone", data.diplomatic_tone));
        container.appendChild(buildCard("Professional Tone", data.professional_tone));
        container.appendChild(buildCard("Casual Team Tone", data.casual_tone));
        container.appendChild(buildCard("Concise Reply", data.concise_draft));
      } catch (err) {
        setStatus("Network error: " + err.message);
      }
    }

    async function runDraft() {
      const prompt = document.getElementById("inputText").value.trim();
      if (!prompt) return setStatus("Please type a short draft idea first.");
      setStatus("Generating drafts...");
      localStorage.setItem("english_tuition_org_key", orgKeyInput.value.trim());

      try {
        const res = await fetch("/draft", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Org-Key": orgKeyInput.value.trim()
          },
          body: JSON.stringify({
            prompt,
            target_language: document.getElementById("language").value,
            audience: document.getElementById("audience").value
          })
        });
        const data = await res.json();
        if (!res.ok) return setStatus("Error: " + (data.detail || res.statusText));

        setStatus("");
        const container = document.getElementById("resultsContainer");
        container.innerHTML = "";
        container.classList.remove("hidden");

        container.appendChild(buildCard("Executive Draft", data.executive_draft));
        container.appendChild(buildCard("Client-Ready Draft", data.client_ready_draft));
        container.appendChild(buildCard("Diplomatic Draft", data.diplomatic_draft));
        container.appendChild(buildCard("Short Reply Draft", data.short_draft));
      } catch (err) {
        setStatus("Network error: " + err.message);
      }
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def home_ui():
    """Serves the built-in mobile-friendly web app."""
    return WEB_APP_HTML


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "app": "English Tuition - Organization Edition v3.1",
        "port": PORT,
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
        "and corporate writing assistant.\n\n"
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
            model="gemini-3.5-flash-lite",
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
            model="gemini-3.5-flash-lite",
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
