# 🤖 AI Chat Studio — LLM APIs & Application Development

A clean, production-style **AI Chat Application** built with **Python + Streamlit** that demonstrates LLM API integration, multi-turn conversation memory, structured JSON outputs, robust error handling, and basic token/cost management.

## ✨ Features

- **Multi-Provider LLM Support:** Switch seamlessly between **Groq** (fastest free tier), **Google Gemini** (free tier), and **OpenAI** — plus automatic provider detection from your API key prefix (`gsk_...`, `AIza...`, `sk-...`) and a built-in **Demo Mode**.
- **Instant Streaming Replies:** Streams tokens in real time with `st.write_stream` for near-zero reply delay.
- **Secure Authentication:** Reads API keys from `.env` (via `python-dotenv`) or **Streamlit Secrets** — never hardcoded or committed to GitHub.
- **Conversation Memory:** Maintains `system`, `user`, and `assistant` message roles with a configurable **sliding-window history trimmer** to optimize token usage.
- **Custom Instructions:** Edit the system prompt freely or pick from quick presets (*General Assistant*, *Python Tutor*, *Concise Summarizer*, *Code Reviewer*).
- **Structured JSON Mode:** Optional mode that validates LLM responses against a **Pydantic** schema (`summary`, `answer`, `key_points`, `follow_up_questions`, `confidence`) with clickable follow-up suggestions.
- **Robust Error Handling & Auto-Fallback:** Gracefully handles missing/invalid API keys, rate limits, timeouts, connection errors, bad requests, and automatically recovers from HTTP 404 retired models using the provider's live `/models` list.
- **Basic API Cost Management:** Tracks input/output/total tokens, estimates session cost in USD, caps `max_tokens` per reply, and enforces a configurable **session token budget** with an 80% warning.
- **Export & Reset:** Download your conversation as JSON or reset chat + usage in one click.

## 📁 Project Structure

```text
ai-chat-app/
├── .streamlit/
│   └── config.toml      # Theme & server settings
├── .env.example         # Safe template for API keys
├── .gitignore           # Excludes .env, secrets.toml, venvs
├── app.py               # Streamlit UI
├── llm_client.py        # LLM API client, Pydantic schema, error & cost handling
├── requirements.txt     # Python dependencies
├── LINKEDIN_POST.md     # Draft post for project submission
└── README.md
```

## 🚀 Run Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Add your API key (free tiers available):**
   Copy `.env.example` to `.env` and fill in at least one key:
   - **Gemini (free tier):** [Google AI Studio](https://aistudio.google.com/apikey) → `GEMINI_API_KEY`
   - **Groq (free tier):** [Groq Console](https://console.groq.com/keys) → `GROQ_API_KEY`
   - **OpenAI:** [OpenAI Platform](https://platform.openai.com/api-keys) → `OPENAI_API_KEY`

   *(Optional: Skip creating `.env` and use **Demo Mode** or paste a key in the sidebar.)*

3. **Start the app:**
   ```bash
   streamlit run app.py
   ```

## 🌐 Deploy Free on Streamlit Community Cloud

1. Push this `ai-chat-app` folder to a **public GitHub repository** (confirm `.env` is **not** uploaded).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app**, pick your repo, branch (`main`), and main file path (`app.py`).
4. Under **Advanced settings → Secrets**, paste your key in TOML format:
   ```toml
   GROQ_API_KEY = "your_real_key_here"
   ```
   *(Or use `GEMINI_API_KEY` / `OPENAI_API_KEY`.)*
5. Click **Deploy** and copy your live URL!

## 🔐 Security Note

- `.env` and `.streamlit/secrets.toml` are both listed in `.gitignore`.
- Never commit or share API keys in public repositories or screenshots.
