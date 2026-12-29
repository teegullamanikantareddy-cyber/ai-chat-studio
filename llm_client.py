"""LLM client module for the AI Chat Studio.

Covers:
1. Multi-provider authentication (Groq, Google Gemini, OpenAI) via .env / Streamlit secrets
2. Smart API key prefix detection so pasted keys route to the right provider
3. Conversation message building (system / user / assistant) + history trimming
4. Real-time token streaming for instant, low-latency replies
5. Structured JSON responses validated with Pydantic
6. Robust error handling with automatic HTTP 404 model fallback
7. Token usage tracking & basic API cost management
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any, Literal

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, Field, ValidationError

load_dotenv()


# ---------------------------------------------------------------------------
# Provider & Model Configuration (Groq listed first for fastest free replies)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelConfig:
    label: str
    input_cost_per_1m: float  # USD per 1M input tokens
    output_cost_per_1m: float  # USD per 1M output tokens
    note: str = ""


@dataclass(frozen=True)
class ProviderConfig:
    key_name: str
    display_name: str
    env_var: str
    base_url: str | None
    key_url: str
    supports_stream_usage: bool
    models: dict[str, ModelConfig]


PROVIDERS: dict[str, ProviderConfig] = {
    "groq": ProviderConfig(
        key_name="groq",
        display_name="Groq (Fastest Free)",
        env_var="GROQ_API_KEY",
        base_url="https://api.groq.com/openai/v1",
        key_url="https://console.groq.com/keys",
        supports_stream_usage=True,
        models={
            "openai/gpt-oss-20b": ModelConfig(
                label="openai/gpt-oss-20b",
                input_cost_per_1m=0.075,
                output_cost_per_1m=0.30,
                note="Ultra-fast free-tier model (instant replies)",
            ),
            "openai/gpt-oss-120b": ModelConfig(
                label="openai/gpt-oss-120b",
                input_cost_per_1m=0.15,
                output_cost_per_1m=0.60,
                note="Stronger reasoning on Groq free tier",
            ),
            "llama-3.3-70b-versatile": ModelConfig(
                label="llama-3.3-70b-versatile",
                input_cost_per_1m=0.59,
                output_cost_per_1m=0.79,
                note="Meta Llama 3.3 70B",
            ),
            "llama-3.1-8b-instant": ModelConfig(
                label="llama-3.1-8b-instant",
                input_cost_per_1m=0.05,
                output_cost_per_1m=0.08,
                note="Lightweight ultra-fast Llama",
            ),
        },
    ),
    "gemini": ProviderConfig(
        key_name="gemini",
        display_name="Google Gemini (Free)",
        env_var="GEMINI_API_KEY",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        key_url="https://aistudio.google.com/apikey",
        supports_stream_usage=False,  # Gemini OpenAI-compat can reject stream_options
        models={
            "gemini-3.8-flash": ModelConfig(
                label="gemini-3.8-flash",
                input_cost_per_1m=0.30,
                output_cost_per_1m=2.50,
                note="Recommended Gemini Flash model",
            ),
            "gemini-3.5-flash-lite": ModelConfig(
                label="gemini-3.5-flash-lite",
                input_cost_per_1m=0.10,
                output_cost_per_1m=0.40,
                note="Fast & lowest cost Gemini model",
            ),
        },
    ),
    "openai": ProviderConfig(
        key_name="openai",
        display_name="OpenAI",
        env_var="OPENAI_API_KEY",
        base_url=None,
        key_url="https://platform.openai.com/api-keys",
        supports_stream_usage=True,
        models={
            "gpt-5.4-mini": ModelConfig(
                label="gpt-5.4-mini",
                input_cost_per_1m=0.40,
                output_cost_per_1m=1.60,
                note="Balanced speed & reasoning",
            ),
            "gpt-4o-mini": ModelConfig(
                label="gpt-4o-mini",
                input_cost_per_1m=0.15,
                output_cost_per_1m=0.60,
                note="Legacy low-cost model",
            ),
        },
    ),
}

SYSTEM_PRESETS: dict[str, str] = {
    "General Assistant": (
        "You are a helpful, clear, and concise AI assistant. "
        "Provide accurate explanations and practical examples when useful."
    ),
    "Python Tutor": (
        "You are a patient Python tutor for beginners. "
        "Explain concepts simply, include short runnable code examples, "
        "and point out common mistakes to avoid."
    ),
    "Concise Summarizer": (
        "You are a sharp summarizer. Respond in short bullet points, "
        "highlighting only the most important takeaways and next actions."
    ),
    "Code Reviewer": (
        "You are a senior software engineer reviewing code. "
        "Focus on bugs, security issues, readability, and quick improvements."
    ),
}


# ---------------------------------------------------------------------------
# Structured Output Schema (Pydantic)
# ---------------------------------------------------------------------------

class StructuredReply(BaseModel):
    summary: str = Field(..., description="One-sentence TL;DR summary of the answer.")
    answer: str = Field(..., description="Clear, helpful main response in Markdown.")
    key_points: list[str] = Field(
        default_factory=list,
        description="2 to 4 concise bullet-point takeaways.",
    )
    follow_up_questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 suggested follow-up questions the user might ask next.",
    )
    confidence: Literal["low", "medium", "high"] = Field(
        default="high",
        description="Confidence level in the answer.",
    )


STRUCTURED_SYSTEM_ADDENDUM = (
    "\n\nRespond ONLY with a valid JSON object matching this exact schema "
    "(no markdown fences, no extra prose):\n"
    "{\n"
    '  "summary": "one-sentence TL;DR",\n'
    '  "answer": "clear detailed answer",\n'
    '  "key_points": ["point 1", "point 2"],\n'
    '  "follow_up_questions": ["question 1", "question 2"],\n'
    '  "confidence": "high" | "medium" | "low"\n'
    "}"
)


# ---------------------------------------------------------------------------
# Response & Error Types
# ---------------------------------------------------------------------------

class LLMClientError(Exception):
    """User-friendly error raised when an LLM call fails."""


@dataclass
class LLMResponse:
    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    model_used: str = ""
    structured: StructuredReply | None = None
    used_estimated_tokens: bool = False
    is_demo: bool = False


# ---------------------------------------------------------------------------
# Helpers: Secrets, Key Detection, Live Model Discovery, Tokens, Cost
# ---------------------------------------------------------------------------

def detect_key_provider(api_key: str) -> str | None:
    """Best-effort provider detection from standard API key prefixes."""
    key = api_key.strip()
    if key.startswith("gsk_"):
        return "groq"
    if key.startswith("AIza"):
        return "gemini"
    if key.startswith("sk-"):
        return "openai"
    return None


def get_api_key(provider_key: str, override_key: str = "") -> str:
    """Resolve API key from sidebar override, .env environment variable, or Streamlit secrets."""
    cleaned_override = override_key.strip()
    if cleaned_override:
        return cleaned_override

    provider = PROVIDERS[provider_key]
    env_val = os.getenv(provider.env_var, "").strip()
    if env_val and not env_val.startswith("your_"):
        return env_val

    try:
        import streamlit as st

        secret_val = str(st.secrets.get(provider.env_var, "")).strip()
        if secret_val and not secret_val.startswith("your_"):
            return secret_val
    except Exception:
        pass

    return ""


def _make_client(provider_key: str, api_key: str, timeout_seconds: float) -> OpenAI:
    provider = PROVIDERS[provider_key]
    kwargs: dict[str, Any] = {
        "api_key": api_key,
        "timeout": timeout_seconds,
        "max_retries": 1,
    }
    if provider.base_url:
        kwargs["base_url"] = provider.base_url
    return OpenAI(**kwargs)


def list_available_models(
    provider_key: str,
    api_key: str,
    timeout_seconds: float = 8.0,
) -> list[str]:
    """Fetch active chat-capable model IDs directly from the provider's /models endpoint."""
    provider = PROVIDERS[provider_key]
    if not api_key:
        return list(provider.models.keys())

    client = _make_client(provider_key, api_key, timeout_seconds)
    skip_tokens = (
        "embedding",
        "embed",
        "tts",
        "whisper",
        "audio",
        "transcribe",
        "image",
        "imagen",
        "veo",
        "moderation",
        "guard",
        "safeguard",
        "aqa",
        "babbage",
        "davinci",
        "sora",
        "realtime",
        "prompt-guard",
        "compound",
        "playai",
        "orpheus",
    )

    response = client.models.list()
    model_ids: list[str] = []
    for item in getattr(response, "data", []):
        raw_id = str(getattr(item, "id", "")).strip()
        if not raw_id:
            continue
        cleaned_id = raw_id.removeprefix("models/")
        lower = cleaned_id.lower()
        if any(tok in lower for tok in skip_tokens):
            continue
        if provider_key == "gemini" and not lower.startswith("gemini"):
            continue
        if provider_key == "openai" and not (
            lower.startswith("gpt")
            or lower.startswith("o1")
            or lower.startswith("o3")
            or lower.startswith("o4")
        ):
            continue
        if cleaned_id not in model_ids:
            model_ids.append(cleaned_id)

    preferred = [m for m in provider.models.keys() if m in model_ids]
    others = sorted(m for m in model_ids if m not in preferred)
    return (preferred + others) or list(provider.models.keys())


def estimate_tokens(text: str) -> int:
    """Fast heuristic token estimate (~4 characters per token for English)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def estimate_cost_usd(
    provider_key: str,
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Estimate API cost in USD from model pricing table."""
    model_cfg = PROVIDERS[provider_key].models.get(model_name)
    if not model_cfg:
        return 0.0
    return (
        (prompt_tokens / 1_000_000) * model_cfg.input_cost_per_1m
        + (completion_tokens / 1_000_000) * model_cfg.output_cost_per_1m
    )


def build_messages(
    system_instruction: str,
    history: list[dict[str, Any]],
    max_history_messages: int,
    structured_mode: bool = False,
) -> list[dict[str, str]]:
    """Build API messages with system prompt + trimmed user/assistant history."""
    system_text = (system_instruction or "").strip() or SYSTEM_PRESETS["General Assistant"]
    if structured_mode:
        system_text += STRUCTURED_SYSTEM_ADDENDUM

    messages: list[dict[str, str]] = [{"role": "system", "content": system_text}]
    recent = history[-max_history_messages:] if max_history_messages > 0 else []
    for item in recent:
        role = item.get("role")
        content = str(item.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})

    return messages


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1)

    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                data = json.loads(text[start : end + 1])
                return data if isinstance(data, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def _parse_structured_reply(raw: str) -> StructuredReply | None:
    data = _extract_json_object(raw)
    if data is None:
        return None
    try:
        return StructuredReply.model_validate(data)
    except ValidationError:
        return None


def _format_api_error(provider: ProviderConfig, model_name: str, exc: Exception) -> LLMClientError:
    if isinstance(exc, AuthenticationError):
        return LLMClientError(
            f"Authentication failed for **{provider.display_name}**. "
            f"Double-check your `{provider.env_var}`."
        )
    if isinstance(exc, RateLimitError):
        return LLMClientError(
            f"Rate limit or quota reached for **{provider.display_name}**. "
            "Wait a few seconds and try again, or switch models."
        )
    if isinstance(exc, APITimeoutError):
        return LLMClientError(
            f"Request to **{provider.display_name}** timed out. Please try again."
        )
    if isinstance(exc, APIConnectionError):
        return LLMClientError(
            f"Could not connect to **{provider.display_name}**. Check your internet connection."
        )
    if isinstance(exc, APIStatusError):
        detail = ""
        if getattr(exc, "body", None):
            detail = f" — `{exc.body}`"
        elif getattr(exc, "message", None):
            detail = f" — {exc.message}"
        return LLMClientError(
            f"**{provider.display_name}** returned HTTP {exc.status_code} for model `{model_name}`{detail}"
        )
    return LLMClientError(f"Unexpected error calling **{provider.display_name}**: {exc}")


# ---------------------------------------------------------------------------
# Demo Mode
# ---------------------------------------------------------------------------

def _demo_reply(user_message: str, structured_mode: bool) -> LLMResponse:
    prompt_tokens = estimate_tokens(user_message) + 20
    if structured_mode:
        structured = StructuredReply(
            summary=f"Demo preview response for: {user_message[:70]}",
            answer=(
                "You're viewing **Demo Mode**. Add a free **Groq** (`gsk_...`) or "
                "**Google Gemini** (`AIza...`) API key in the sidebar for live, instant AI replies!"
            ),
            key_points=[
                "Groq gives the fastest real-time streaming replies on a free tier.",
                "Structured JSON mode validates every reply against a Pydantic schema.",
                "Toggle off Demo Mode once your key is pasted.",
            ],
            follow_up_questions=[
                "How do I get a free Groq API key?",
                "How does streaming reduce delay?",
            ],
            confidence="high",
        )
        content = structured.model_dump_json(indent=2)
        completion_tokens = estimate_tokens(content)
        return LLMResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            estimated_cost_usd=0.0,
            model_used="demo",
            structured=structured,
            used_estimated_tokens=True,
            is_demo=True,
        )

    content = (
        f"**[Demo Mode]** I received: *\"{user_message}\"*\n\n"
        "For **instant, zero-delay live replies**, get a free **Groq API key** at "
        "[console.groq.com/keys](https://console.groq.com/keys), paste it in the sidebar, "
        "and toggle off **Demo Mode**!"
    )
    completion_tokens = estimate_tokens(content)
    return LLMResponse(
        content=content,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        estimated_cost_usd=0.0,
        model_used="demo",
        used_estimated_tokens=True,
        is_demo=True,
    )


def _create_with_fallback(
    client: OpenAI,
    provider_key: str,
    api_key: str,
    request_kwargs: dict[str, Any],
    structured_mode: bool = False,
) -> tuple[Any, str]:
    """Send request with automatic fallback for response_format, max_tokens, and HTTP 404 model."""
    tried_model = str(request_kwargs["model"])
    try:
        return client.chat.completions.create(**request_kwargs), tried_model
    except BadRequestError as exc:
        err_text = str(exc).lower()
        if structured_mode and "response_format" in err_text:
            request_kwargs.pop("response_format", None)
            return client.chat.completions.create(**request_kwargs), tried_model
        if "max_tokens" in err_text and "max_completion_tokens" in err_text:
            val = request_kwargs.pop("max_tokens")
            request_kwargs["max_completion_tokens"] = val
            return client.chat.completions.create(**request_kwargs), tried_model
        if "stream_options" in err_text:
            request_kwargs.pop("stream_options", None)
            return client.chat.completions.create(**request_kwargs), tried_model
        raise
    except APIStatusError as exc:
        # Auto-recover from HTTP 404 (retired/unavailable model) by picking a live model
        if exc.status_code == 404:
            try:
                live_models = list_available_models(provider_key, api_key, timeout_seconds=8.0)
            except Exception:
                raise exc
            fallback = next((m for m in live_models if m != tried_model), None)
            if fallback:
                request_kwargs["model"] = fallback
                return client.chat.completions.create(**request_kwargs), fallback
        raise


# ---------------------------------------------------------------------------
# Streaming Chat Call (instant first-token display)
# ---------------------------------------------------------------------------

def stream_chat_completion(
    provider_key: str,
    model_name: str,
    api_key: str,
    system_instruction: str,
    history: list[dict[str, Any]],
    temperature: float = 0.7,
    max_tokens: int = 512,
    max_history_messages: int = 12,
    demo_mode: bool = False,
    timeout_seconds: float = 30.0,
) -> tuple[Generator[str, None, None], dict[str, Any]]:
    """Return a text-chunk generator and a mutable stats dict populated once streaming completes."""
    if not history or not str(history[-1].get("content", "")).strip():
        raise LLMClientError("Please enter a non-empty message before sending.")

    latest_user_message = str(history[-1]["content"]).strip()
    stats: dict[str, Any] = {
        "content": "",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "model_used": model_name,
        "estimated": False,
        "is_demo": demo_mode,
    }

    if demo_mode:
        demo = _demo_reply(latest_user_message, structured_mode=False)

        def _demo_gen() -> Generator[str, None, None]:
            for word in demo.content.split(" "):
                yield word + " "
            stats.update(
                {
                    "content": demo.content,
                    "prompt_tokens": demo.prompt_tokens,
                    "completion_tokens": demo.completion_tokens,
                    "total_tokens": demo.total_tokens,
                    "cost_usd": 0.0,
                    "model_used": "demo",
                    "estimated": True,
                    "is_demo": True,
                }
            )

        return _demo_gen(), stats

    provider = PROVIDERS[provider_key]
    if not api_key:
        raise LLMClientError(
            f"Missing API key for **{provider.display_name}**. "
            f"Paste it in the sidebar, set `{provider.env_var}` in `.env`, "
            f"or turn on **Demo Mode**."
        )

    messages = build_messages(
        system_instruction=system_instruction,
        history=history,
        max_history_messages=max_history_messages,
        structured_mode=False,
    )
    client = _make_client(provider_key, api_key, timeout_seconds)

    request_kwargs: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    if provider.supports_stream_usage:
        request_kwargs["stream_options"] = {"include_usage": True}

    try:
        stream, model_used = _create_with_fallback(
            client, provider_key, api_key, request_kwargs, structured_mode=False
        )
    except Exception as exc:
        raise _format_api_error(provider, model_name, exc) from exc

    stats["model_used"] = model_used

    def _token_gen() -> Generator[str, None, None]:
        chunks: list[str] = []
        usage_obj = None
        try:
            for event in stream:
                if getattr(event, "usage", None) is not None:
                    usage_obj = event.usage
                choices = getattr(event, "choices", None)
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                piece = getattr(delta, "content", None) if delta else None
                if piece:
                    chunks.append(piece)
                    yield piece
        except Exception as exc:
            raise _format_api_error(provider, model_used, exc) from exc

        full_text = "".join(chunks).strip()
        if usage_obj and getattr(usage_obj, "total_tokens", None):
            p_tok = int(usage_obj.prompt_tokens or 0)
            c_tok = int(usage_obj.completion_tokens or 0)
            t_tok = int(usage_obj.total_tokens)
            used_est = False
        else:
            p_tok = estimate_tokens(" ".join(m["content"] for m in messages))
            c_tok = estimate_tokens(full_text)
            t_tok = p_tok + c_tok
            used_est = True

        stats.update(
            {
                "content": full_text,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": t_tok,
                "cost_usd": estimate_cost_usd(provider_key, model_used, p_tok, c_tok),
                "model_used": model_used,
                "estimated": used_est,
                "is_demo": False,
            }
        )

    return _token_gen(), stats


# ---------------------------------------------------------------------------
# Non-Streaming Call (used for Structured JSON Mode)
# ---------------------------------------------------------------------------

def send_chat_completion(
    provider_key: str,
    model_name: str,
    api_key: str,
    system_instruction: str,
    history: list[dict[str, Any]],
    temperature: float = 0.7,
    max_tokens: int = 512,
    max_history_messages: int = 12,
    structured_mode: bool = False,
    demo_mode: bool = False,
    timeout_seconds: float = 30.0,
) -> LLMResponse:
    """Send a non-streaming chat request (used for Structured JSON output)."""
    if not history or not str(history[-1].get("content", "")).strip():
        raise LLMClientError("Please enter a non-empty message before sending.")

    latest_user_message = str(history[-1]["content"]).strip()
    if demo_mode:
        return _demo_reply(latest_user_message, structured_mode)

    provider = PROVIDERS[provider_key]
    if not api_key:
        raise LLMClientError(
            f"Missing API key for **{provider.display_name}**. "
            f"Paste it in the sidebar, set `{provider.env_var}` in `.env`, "
            f"or turn on **Demo Mode**."
        )

    messages = build_messages(
        system_instruction=system_instruction,
        history=history,
        max_history_messages=max_history_messages,
        structured_mode=structured_mode,
    )
    client = _make_client(provider_key, api_key, timeout_seconds)

    request_kwargs: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if structured_mode:
        request_kwargs["response_format"] = {"type": "json_object"}

    try:
        completion, model_used = _create_with_fallback(
            client, provider_key, api_key, request_kwargs, structured_mode=structured_mode
        )
    except Exception as exc:
        raise _format_api_error(provider, model_name, exc) from exc

    if not completion.choices:
        raise LLMClientError("The LLM returned an empty response. Please try again.")

    raw_content = (completion.choices[0].message.content or "").strip()
    if not raw_content:
        raise LLMClientError("The model returned empty text. Try increasing `max_tokens`.")

    usage = getattr(completion, "usage", None)
    if usage and getattr(usage, "total_tokens", None):
        prompt_tokens = int(usage.prompt_tokens or 0)
        completion_tokens = int(usage.completion_tokens or 0)
        total_tokens = int(usage.total_tokens)
        used_estimate = False
    else:
        prompt_tokens = estimate_tokens(" ".join(m["content"] for m in messages))
        completion_tokens = estimate_tokens(raw_content)
        total_tokens = prompt_tokens + completion_tokens
        used_estimate = True

    cost_usd = estimate_cost_usd(provider_key, model_used, prompt_tokens, completion_tokens)
    structured_obj = _parse_structured_reply(raw_content) if structured_mode else None
    display_content = (
        structured_obj.model_dump_json(indent=2) if structured_obj is not None else raw_content
    )

    return LLMResponse(
        content=display_content,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=cost_usd,
        model_used=model_used,
        structured=structured_obj,
        used_estimated_tokens=used_estimate,
        is_demo=False,
    )
