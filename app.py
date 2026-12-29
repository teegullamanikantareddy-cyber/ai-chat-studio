"""Streamlit AI Chat Studio.

Features:
- Real-time streaming responses for instant, low-delay replies
- Smart API key auto-detection (Groq gsk_..., Gemini AIza..., OpenAI sk-...)
- Automatic HTTP 404 model fallback + optional live model refresh button
- User input, AI responses, and persistent chat history
- Custom instructions (system prompt) with quick presets
- Structured JSON response mode (Pydantic-validated)
- Token usage & estimated API cost tracker with session budget guard
- Chat export (JSON) and clear conversation button
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import streamlit as st

from llm_client import (
    PROVIDERS,
    SYSTEM_PRESETS,
    LLMClientError,
    StructuredReply,
    detect_key_provider,
    get_api_key,
    list_available_models,
    send_chat_completion,
    stream_chat_completion,
)

# ---------------------------------------------------------------------------
# Page Setup & Styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AI Chat Studio",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .status-pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.4rem;
    }
    .pill-ok {
        background-color: #DCFCE7;
        color: #166534;
    }
    .pill-demo {
        background-color: #FEF3C7;
        color: #92400E;
    }
    .pill-warn {
        background-color: #FEE2E2;
        color: #991B1B;
    }
    .token-caption {
        font-size: 0.78rem;
        color: #6B7280;
        margin-top: 0.35rem;
    }
    .structured-card {
        border: 1px solid #E5E7EB;
        border-left: 4px solid #4F46E5;
        border-radius: 0.5rem;
        padding: 0.85rem 1rem;
        background-color: #F9FAFB;
        margin-bottom: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=300, show_spinner=False)
def cached_list_models(provider_key: str, api_key: str) -> list[str]:
    return list_available_models(provider_key, api_key)


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------

def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "messages": [],
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "total_tokens": 0,
        "total_cost_usd": 0.0,
        "preset_choice": "General Assistant",
        "system_instruction": SYSTEM_PRESETS["General Assistant"],
        "pending_prompt": None,
        "live_models_cache": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_conversation() -> None:
    st.session_state.messages = []
    st.session_state.total_prompt_tokens = 0
    st.session_state.total_completion_tokens = 0
    st.session_state.total_tokens = 0
    st.session_state.total_cost_usd = 0.0
    st.session_state.pending_prompt = None


def render_structured_reply(structured: StructuredReply, raw_json: str, msg_idx: int) -> None:
    st.markdown(
        f'<div class="structured-card"><strong>Summary:</strong> {structured.summary}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(structured.answer)

    if structured.key_points:
        st.markdown("**Key Points**")
        for point in structured.key_points:
            st.markdown(f"- {point}")

    st.caption(f"Confidence: `{structured.confidence.upper()}`")

    if structured.follow_up_questions:
        st.markdown("**Suggested follow-ups**")
        cols = st.columns(len(structured.follow_up_questions))
        for q_idx, (col, question) in enumerate(zip(cols, structured.follow_up_questions)):
            if col.button(question, key=f"followup_{msg_idx}_{q_idx}", use_container_width=True):
                st.session_state.pending_prompt = question
                st.rerun()

    with st.expander("View raw structured JSON"):
        st.code(raw_json, language="json")


def render_message(msg: dict[str, Any], idx: int) -> None:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("structured"):
            structured = StructuredReply.model_validate(msg["structured"])
            render_structured_reply(structured, msg["content"], idx)
        else:
            st.markdown(msg["content"])

        meta = msg.get("meta")
        if msg["role"] == "assistant" and meta:
            est_flag = "~" if meta.get("estimated") else ""
            demo_tag = " · Demo" if meta.get("is_demo") else ""
            model_tag = f" · `{meta['model_used']}`" if meta.get("model_used") and not meta.get("is_demo") else ""
            cost_str = f"${meta['cost_usd']:.6f}" if meta["cost_usd"] > 0 else "$0.00"
            st.markdown(
                f'<div class="token-caption">'
                f"Tokens: {est_flag}{meta['prompt_tokens']} in / "
                f"{est_flag}{meta['completion_tokens']} out "
                f"({est_flag}{meta['total_tokens']} total) · "
                f"Est. cost: {cost_str}{model_tag}{demo_tag}"
                f"</div>",
                unsafe_allow_html=True,
            )


init_session_state()

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("⚙️ Settings")

    # 1. Provider & API Key (auto-routes if key prefix matches another provider!)
    selected_provider_key = st.selectbox(
        "LLM Provider",
        options=list(PROVIDERS.keys()),
        format_func=lambda k: PROVIDERS[k].display_name,
        index=0,
        help="Groq is recommended for the fastest free-tier replies.",
    )
    override_api_key = st.text_input(
        "API Key (paste any Groq / Gemini / OpenAI key)",
        type="password",
        placeholder="gsk_... or AIza... or sk-...",
        help="Auto-detects provider from key prefix! Also reads .env / Streamlit Secrets automatically.",
    )

    # Smart routing: if user pasted a key belonging to another provider, switch automatically!
    detected_provider = detect_key_provider(override_api_key) if override_api_key.strip() else None
    active_provider_key = detected_provider or selected_provider_key
    provider = PROVIDERS[active_provider_key]
    resolved_api_key = get_api_key(active_provider_key, override_api_key)

    if detected_provider and detected_provider != selected_provider_key:
        st.info(f"🔀 Auto-switched to **{provider.display_name}** based on your key.")

    # 2. Model Selection (instant defaults + optional button to fetch live list)
    default_models = list(provider.models.keys())
    live_models = st.session_state.live_models_cache.get(active_provider_key, default_models)

    model_options = live_models + ["Custom model ID..."]
    selected_model = st.selectbox(
        "Model",
        options=model_options,
        index=0,
        help="HTTP 404 errors auto-fallback to a live model from your provider.",
    )
    if selected_model == "Custom model ID...":
        model_name = (
            st.text_input(
                "Enter model ID",
                value=default_models[0],
                placeholder="e.g. openai/gpt-oss-20b",
            ).strip()
            or default_models[0]
        )
    else:
        model_name = selected_model

    if resolved_api_key and st.button("🔄 Load live models", use_container_width=True):
        try:
            fetched = cached_list_models(active_provider_key, resolved_api_key)
            st.session_state.live_models_cache[active_provider_key] = fetched
            st.success(f"Loaded {len(fetched)} live models!")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not fetch models: {exc}")

    # Default Demo Mode OFF if user has pasted a key!
    demo_mode = st.toggle(
        "Demo Mode (no API key needed)",
        value=not bool(resolved_api_key),
        help="Turns off automatically once a valid API key is pasted.",
    )

    if demo_mode:
        st.markdown('<span class="status-pill pill-demo">● Demo Mode Active</span>', unsafe_allow_html=True)
    elif resolved_api_key:
        st.markdown(
            f'<span class="status-pill pill-ok">● {provider.display_name} Connected</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<span class="status-pill pill-warn">● Missing {provider.env_var}</span>',
            unsafe_allow_html=True,
        )
        st.caption(f"Get free key: [{provider.display_name}]({provider.key_url})")

    st.divider()

    # 3. Custom Instructions
    st.subheader("🧭 Custom Instructions")
    preset = st.selectbox(
        "Quick preset",
        options=list(SYSTEM_PRESETS.keys()) + ["Custom"],
        index=0,
    )
    if preset != "Custom" and preset != st.session_state.preset_choice:
        st.session_state.preset_choice = preset
        st.session_state.system_instruction = SYSTEM_PRESETS[preset]

    system_instruction = st.text_area(
        "System prompt",
        key="system_instruction",
        height=100,
        help="Sent with every request as the `system` role message.",
    )

    st.divider()

    # 4. Response Mode & Model Parameters
    st.subheader("🎛️ Model & Token Controls")
    structured_mode = st.toggle(
        "Structured JSON Mode",
        value=False,
        help="Standard mode streams words instantly. Structured mode returns validated JSON cards.",
    )
    temperature = st.slider("Temperature (creativity)", 0.0, 1.5, 0.7, 0.1)
    max_tokens = st.slider("Max response tokens", 128, 2048, 512, 64)
    max_history = st.slider("History window (messages)", 2, 30, 12, 2)
    token_budget = st.number_input("Session token budget", 1000, 500000, 20000, 1000)

    st.divider()

    # 5. Live Cost & Token Dashboard
    st.subheader("📊 Session Usage")
    c1, c2 = st.columns(2)
    c1.metric("Total Tokens", f"{st.session_state.total_tokens:,}")
    c2.metric("Est. Cost", f"${st.session_state.total_cost_usd:.5f}")

    usage_ratio = min(1.0, st.session_state.total_tokens / max(1, token_budget))
    st.progress(usage_ratio, text=f"Budget used: {usage_ratio * 100:.1f}%")
    if 0.8 <= usage_ratio < 1.0:
        st.warning("Approaching your session token budget (80%+ used).")
    elif usage_ratio >= 1.0:
        st.error("Session token budget reached. Clear chat or raise the budget.")

    st.divider()

    # 6. Actions
    export_payload = json.dumps(
        {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "provider": provider.display_name,
            "model": model_name,
            "system_instruction": system_instruction,
            "total_tokens": st.session_state.total_tokens,
            "estimated_cost_usd": round(st.session_state.total_cost_usd, 6),
            "messages": [
                {"role": m["role"], "content": m["content"]} for m in st.session_state.messages
            ],
        },
        indent=2,
    )
    st.download_button(
        "⬇️ Export Chat (JSON)",
        data=export_payload,
        file_name="ai_chat_history.json",
        mime="application/json",
        use_container_width=True,
        disabled=len(st.session_state.messages) == 0,
    )
    if st.button("🗑️ Clear Chat & Reset Usage", use_container_width=True):
        reset_conversation()
        st.rerun()


# ---------------------------------------------------------------------------
# Main Chat Area
# ---------------------------------------------------------------------------

st.title("⚡ AI Chat Studio")
st.caption(
    f"Provider: **{provider.display_name}** (`{model_name}`) · "
    f"Mode: **{'Structured JSON' if structured_mode else 'Instant Streaming'}** · "
    f"Memory window: last **{max_history}** messages"
)

if not st.session_state.messages:
    st.info(
        "👋 Ready! Paste a free **Groq** key (`gsk_...` from console.groq.com/keys) "
        "in the sidebar for instant streaming replies — or try a prompt below in Demo Mode."
    )
    sample_cols = st.columns(3)
    samples = [
        "Explain REST APIs in 3 simple bullet points.",
        "Write a Python function to reverse a string with a quick test.",
        "Give me 3 tips to reduce LLM API token costs.",
    ]
    for idx, (col, sample) in enumerate(zip(sample_cols, samples)):
        if col.button(sample, key=f"sample_{idx}", use_container_width=True):
            st.session_state.pending_prompt = sample
            st.rerun()

# Render conversation history
for idx, msg in enumerate(st.session_state.messages):
    render_message(msg, idx)

# Handle input from chat box or clicked sample/follow-up button
user_input = st.chat_input("Type your message...")
if st.session_state.pending_prompt:
    user_input = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if user_input:
    cleaned = user_input.strip()
    if not cleaned:
        st.warning("Please enter a message before sending.")
        st.stop()

    if st.session_state.total_tokens >= token_budget:
        st.error("Session token budget reached. Clear chat or raise the budget in the sidebar.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": cleaned})
    with st.chat_message("user"):
        st.markdown(cleaned)

    with st.chat_message("assistant"):
        if structured_mode:
            with st.spinner("Generating structured reply..."):
                try:
                    reply = send_chat_completion(
                        provider_key=active_provider_key,
                        model_name=model_name,
                        api_key=resolved_api_key,
                        system_instruction=system_instruction,
                        history=st.session_state.messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        max_history_messages=max_history,
                        structured_mode=True,
                        demo_mode=demo_mode,
                    )
                except LLMClientError as err:
                    st.session_state.messages.pop()
                    st.error(f"⚠️ {err}")
                    st.stop()

            st.session_state.total_prompt_tokens += reply.prompt_tokens
            st.session_state.total_completion_tokens += reply.completion_tokens
            st.session_state.total_tokens += reply.total_tokens
            st.session_state.total_cost_usd += reply.estimated_cost_usd

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": reply.content,
                    "structured": reply.structured.model_dump() if reply.structured else None,
                    "meta": {
                        "prompt_tokens": reply.prompt_tokens,
                        "completion_tokens": reply.completion_tokens,
                        "total_tokens": reply.total_tokens,
                        "cost_usd": reply.estimated_cost_usd,
                        "model_used": reply.model_used,
                        "estimated": reply.used_estimated_tokens,
                        "is_demo": reply.is_demo,
                    },
                }
            )
            st.rerun()
        else:
            try:
                token_gen, stats = stream_chat_completion(
                    provider_key=active_provider_key,
                    model_name=model_name,
                    api_key=resolved_api_key,
                    system_instruction=system_instruction,
                    history=st.session_state.messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    max_history_messages=max_history,
                    demo_mode=demo_mode,
                )
                streamed_text = st.write_stream(token_gen)
            except LLMClientError as err:
                st.session_state.messages.pop()
                st.error(f"⚠️ {err}")
                st.stop()

            final_content = stats["content"] or str(streamed_text or "").strip()
            st.session_state.total_prompt_tokens += stats["prompt_tokens"]
            st.session_state.total_completion_tokens += stats["completion_tokens"]
            st.session_state.total_tokens += stats["total_tokens"]
            st.session_state.total_cost_usd += stats["cost_usd"]

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": final_content,
                    "structured": None,
                    "meta": {
                        "prompt_tokens": stats["prompt_tokens"],
                        "completion_tokens": stats["completion_tokens"],
                        "total_tokens": stats["total_tokens"],
                        "cost_usd": stats["cost_usd"],
                        "model_used": stats["model_used"],
                        "estimated": stats["estimated"],
                        "is_demo": stats["is_demo"],
                    },
                }
            )
            st.rerun()
