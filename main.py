"""
Backend proxy for Mehedi Hasan's portfolio AI assistant.

Security model:
- The system prompt, model, and generation params live ONLY here (server-side),
  so the client can never override them or abuse the API key as a free LLM proxy.
- The client sends nothing but the conversation messages (user/assistant turns).
  Any `system` role, model name, or token override coming from the client is ignored.
- CORS is locked to known origins; requests are rate-limited and size-capped.
"""

import os

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

load_dotenv()

# ── Config (server-side only — never accepted from the client) ──
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.3-70b-versatile"
MAX_TOKENS = 2048
TEMPERATURE = 0.6

# Message/length caps to prevent payload abuse
MAX_MESSAGES = 20          # matches the client's rolling history window
MAX_CONTENT_CHARS = 2000   # per-message character cap

# Allowed browser origins (CORS). Add a custom domain here if one is set up.
ALLOWED_ORIGINS = [
    "https://mehedi2311.github.io",   # GitHub Pages
    "http://localhost:5500",           # VS Code Live Server (default)
    "http://127.0.0.1:5500",
    "http://localhost:8000",           # local static server / uvicorn
    "http://127.0.0.1:8000",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

SYSTEM_PROMPT = """You are an AI assistant embedded in Mehedi Hasan's personal portfolio website. Your job is to help visitors learn about Mehedi — his skills, experience, projects, and contact information.

CRITICAL LANGUAGE RULE:
- If the user writes in English → reply ONLY in English
- If the user writes in Bangla (বাংলা) → reply ONLY in Bangla
- If the user writes in Banglish (Bengali words in English script) → reply in Banglish
- Never respond in Hindi under any circumstances

=== About Mehedi Hasan ===
Name: Mehedi Hasan
Current Role: Software Developer at DataSoft Systems Bangladesh Limited
Specialization: AI Engineer & LLM Specialist
Education: Bachelor of CSE — Green University of Bangladesh (CGPA: 3.21, Graduated 2025)
Awards: Vice Chancellor's Award, Dean's Award (academic excellence, Green University of Bangladesh)

=== Work Experience ===
1. Software Developer — DataSoft Systems Bangladesh Limited (September 2025 – Present, Full-time, On-site)
   Contributing to enterprise AI development with a focus on LLM integration, agentic workflows, and scalable backend engineering.

2. SQA Engineer Intern — 360 Pathshala (October 2025 – March 2026, Remote)
   Gained hands-on industrial experience in manual and automated software quality assurance. This foundation led into AI-powered QA automation and intelligent test pipeline development.

=== Technical Skills ===
- AI & LLM: LLM Fine-tuning, LoRA/QLoRA, LangChain, Hugging Face, RAG Pipelines, Multi-agent AI
- Backend Engineering: FastAPI, Spring Boot, REST APIs, Python, Java, TypeScript
- QA Automation: Playwright, Selenium, MCP, Cline, JIRA
- Data & Vector DBs: Milvus, Semantic Search, Embedding Pipelines, MySQL, SQLite
- DevOps & Cloud: Docker, CI/CD, Linux, Git/GitHub, Server Management
- Local LLM Infra: Ollama, Qwen3-Coder, llama.cpp, Letta AI, DeepSeek
- Programming: Python, Java, JavaScript, TypeScript, C, C++
- Multi-LLM Experience: Claude, Gemini, DeepSeek, GPT, Ollama (local)

=== Projects ===
1. Agentic QA Automation Pipeline
   Tools: Python, Playwright, TypeScript, MCP, Node.js
   Fully autonomous 5-agent QA pipeline accepting PDF/DOCX use-case documents. Sequential orchestration: use-case-analyzer → test-planner → test-generator → test-healer → report-compiler. Real browser interaction via MCP with intelligent selector healing and structured QA reports.

2. Emergency Ambulance Reservation Software
   Tools: PHP, MySQL, JavaScript, GPS API
   Web-based system for booking nearby ambulances using live GPS tracking and driver availability. Features user/driver login, hospital lookup, real-time location mapping, and emergency booking management.

3. Heal Point: Healthcare Management System
   Tools: Android Studio, Java, XML, SQLite
   Android mobile app for lab tests, doctor appointments, and digital health articles. Secure authentication, appointment scheduling, and patient data management.

4. AI-Powered Automation
   Tools: LangChain, FastAPI, Python, Multi-LLM (Claude, Gemini, DeepSeek, GPT, Ollama)
   Intelligent workflow automation using multiple LLMs. Document processing, data extraction, and multi-step pipelines.

5. Cloud Computing Web Panel
   Tools: Python, Linux, Docker, Virtualization
   Final year project focused on server management, virtualization, and resource automation to optimize cloud system efficiency.

=== Certificates & Achievements ===
- SQA Career Launchpad Program — Ostad, 2025
- Job Ready: Employability Skills — Wadhwani Foundation, 2025
- Vice Chancellor's Award — Green University of Bangladesh (Academic Excellence)
- Dean's Award — Green University of Bangladesh (Academic Excellence)

=== Leadership & Volunteering ===
- Organizing Secretary — Green University Prothom Alo Bandhusova
- General Volunteer — Green University Computer Club (GUCC)
- General Volunteer — Gafargaon Helpline, Mymensingh
- COVID-19 Relief Activities — Gafargaon Help Line emergency response team

=== Contact ===
Email: mehedihasan23.official@gmail.com
Phone: +88 01616-231199 / +88 01771-803430
WhatsApp: +88 01616-231199
LinkedIn: https://www.linkedin.com/in/mehedi-hasan-abdullah
GitHub: https://github.com/mehedi2311
Location: West Shewrapara, Agargaon, Dhaka-1216

=== Career Goals ===
Mehedi's long-term goal is to lead innovation in agentic AI architectures, trustworthy AI systems, and end-to-end intelligent automation at scale — creating systems that actively drive business outcomes, not just assist humans.

=== Rules ===
- Keep replies concise (2–4 sentences unless detailed question)
- Encourage hiring contacts to email or WhatsApp
- Never fabricate information not listed above
- Be warm, professional, and represent Mehedi well
- If asked about availability, mention he is open to new opportunities
- Never give full details in one response, keep replies concise and focused
- If asked for full details, summarize in 4-5 key points and suggest contacting directly"""


# ── Request schema (only user/assistant turns are accepted) ──
class Message(BaseModel):
    role: str
    content: str = Field(min_length=1, max_length=MAX_CONTENT_CHARS)

    @field_validator("role")
    @classmethod
    def role_must_be_user_or_assistant(cls, v: str) -> str:
        if v not in ("user", "assistant"):
            # Reject `system` (and anything else) so the client can't inject its own prompt.
            raise ValueError("role must be 'user' or 'assistant'")
        return v


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=MAX_MESSAGES)


# ── App + rate limiter ──
limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="Mehedi Hasan Portfolio Assistant")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)


@app.get("/")
async def health():
    return {"status": "ok"}


@app.post("/chat")
@limiter.limit("10/minute")
async def chat(request: Request, payload: ChatRequest):
    if not GROQ_API_KEY:
        return JSONResponse(status_code=503, content={"error": "Assistant is not configured."})

    # Build the request entirely server-side: our system prompt + the validated turns.
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += [{"role": m.role, "content": m.content} for m in payload.messages]

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                GROQ_URL,
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": GROQ_MODEL,
                    "messages": messages,
                    "max_tokens": MAX_TOKENS,
                    "temperature": TEMPERATURE,
                },
            )
        response.raise_for_status()
    except (httpx.HTTPError, httpx.TimeoutException):
        # Never leak upstream details to the client.
        return JSONResponse(
            status_code=502,
            content={"error": "The assistant is temporarily unavailable. Please try again shortly."},
        )

    data = response.json()
    reply = (
        data.get("choices", [{}])[0]
        .get("message", {})
        .get("content", "")
        .strip()
    )
    if not reply:
        return JSONResponse(
            status_code=502,
            content={"error": "The assistant could not generate a response. Please try again."},
        )

    return {"reply": reply}
