"""
gemini_client.py
================
(Name kept for backward compatibility: every script imports from it. Since
version 3 it talks to SEVERAL providers -- NVIDIA, Groq, Mistral, OpenRouter,
Gemini, local Ollama -- all through the same OpenAI-style API.)

The ONE place every LLM call goes through. Handles:
  * routing -- generate_text(..., model=X) sends the call to model X:
        model=None             -> SCORER_MODEL (scoring, poles, checks)
        model="gemma"          -> MODEL_POOL["gemma"] (an agent's post writer)
        model={...spec dict...}-> that spec directly
  * pacing per provider -- each provider gets its own requests-per-minute
    budget and its own limit on calls in flight (config.PROVIDERS), so calls
    to different providers run side by side without tripping rate limits.
  * reasoning control -- a model's "extra_body" (e.g. Nemotron's
    enable_thinking=False) is sent with its calls; if an endpoint rejects it,
    that model continues without it. Visible <think> blocks are stripped.
  * errors -- per-minute limits are retried with backoff (respecting the
    server's retry-after header); daily/monthly quota errors raise
    DailyQuotaExceeded; errors retrying can't fix (bad key, unknown model)
    raise FatalAPIError immediately, naming the provider and model.
  * extract_final_post() -- pulls the real post out of a model's reply.
"""

import os
import re
import threading
import time
import json
from collections import deque
from typing import Optional

import openai
from openai import OpenAI

from config import (
    PROVIDERS, MODEL_POOL, SCORER_MODEL,
    MAX_RETRIES_PER_MINUTE_LIMIT, BASE_BACKOFF_SECONDS, REQUEST_TIMEOUT_SECONDS,
    FINAL_POST_MARKER, USE_DETAILED_THINKING_OFF,
)

NO_MARKER_PREFIX = "[NO_FINAL_POST_MARKER_FOUND] "


class DailyQuotaExceeded(Exception):
    """Long-term (daily/monthly) quota hit: stop and come back later."""


class TransientRetriesExhausted(Exception):
    """A retryable error persisted past MAX_RETRIES_PER_MINUTE_LIMIT attempts."""


class FatalAPIError(Exception):
    """An error retrying can't fix (bad key, unknown model, bad request)."""


_NON_RETRYABLE = (openai.AuthenticationError, openai.PermissionDeniedError,
                  openai.NotFoundError, openai.BadRequestError,
                  openai.UnprocessableEntityError)


# ---------------------------------------------------------------------------
# Model specs, clients and per-provider pacing
# ---------------------------------------------------------------------------
def resolve_model(model=None) -> dict:
    """Returns a spec dict {provider, model, extra_body?, label}."""
    if model is None:
        spec, label = SCORER_MODEL, "scorer"
    elif isinstance(model, dict):
        spec, label = model, model.get("label", model.get("model", "?"))
    elif model in MODEL_POOL:
        spec, label = MODEL_POOL[model], model
    else:
        raise FatalAPIError(f"Unknown model key {model!r}. Keys in MODEL_POOL: {', '.join(MODEL_POOL)}.")
    out = dict(spec)
    out.setdefault("label", label)
    return out


def provider_key(provider: str) -> Optional[str]:
    env = PROVIDERS[provider]["key_env"]
    return "ollama" if env is None else os.getenv(env)


_clients, _client_lock = {}, threading.Lock()


def _client(provider: str) -> OpenAI:
    with _client_lock:
        if provider not in _clients:
            key = provider_key(provider)
            if not key:
                env = PROVIDERS[provider]["key_env"]
                raise FatalAPIError(
                    f"No API key for provider '{provider}'. Add {env}=... to your .env file "
                    f"(see .env.example), or remove that provider's models from MODEL_POOL in config.py.")
            _clients[provider] = OpenAI(api_key=key, base_url=PROVIDERS[provider]["base_url"],
                                        timeout=REQUEST_TIMEOUT_SECONDS, max_retries=0)
        return _clients[provider]


class _Pacer:
    """Sliding-window requests-per-minute limit + a cap on calls in flight, per provider."""

    def __init__(self, rpm: int, concurrency: int):
        self.rpm = max(1, int(rpm))
        self.times = deque()
        self.lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(max(1, int(concurrency)))

    def wait_turn(self):
        while True:
            with self.lock:
                now = time.time()
                while self.times and now - self.times[0] > 60:
                    self.times.popleft()
                if len(self.times) < self.rpm:
                    self.times.append(now)
                    return
                wait = 60 - (now - self.times[0]) + 0.05
            time.sleep(max(wait, 0.05))


_pacers = {name: _Pacer(p["rpm"], p["concurrency"]) for name, p in PROVIDERS.items()}
_extra_body_off = set()          # model labels whose extra_body the endpoint rejected
_extra_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def _looks_like_long_term_quota_error(error_text: str) -> bool:
    lowered = error_text.lower()
    signals = ["per day", "perday", "daily limit", "daily quota", "per month", "permonth",
               "monthly limit", "monthly quota", "insufficient_quota", "tokens per day",
               "requests per day", "(tpd)", "(rpd)", "free-models-per-day", "credits"]
    return any(s in lowered for s in signals)


def _extract_retry_after_seconds(error: Exception, error_text: str) -> Optional[float]:
    resp = getattr(error, "response", None)
    if resp is not None:
        try:
            h = resp.headers.get("retry-after")
            if h:
                return float(h)
        except (ValueError, AttributeError):
            pass
    m = re.search(r"(?:retry|try again)[-_ ]?(?:after|in)['\"]?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*s", error_text,
                  re.IGNORECASE)
    if m:
        return float(m.group(1))
    m = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", error_text)
    return float(m.group(1)) if m else None


_THINK_BLOCK = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE)


def strip_reasoning_blocks(text: str) -> str:
    """Removes <think>...</think> sections if the model put its reasoning inline."""
    text = _THINK_BLOCK.sub("", text or "")
    if "</think>" in text.lower():
        text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
    return text.strip()


def extract_final_post(raw_text: str) -> str:
    """
    Returns the post text after the LAST FINAL_POST: marker (rsplit, Bug 3 fix:
    models sometimes narrate the marker earlier while planning). Only the first
    non-empty line after the marker is kept, and stray markdown/quote characters
    (e.g. **FINAL_POST:** "...") are trimmed. With no marker at all, returns
    NO_MARKER_PREFIX + the tail of the reply (simulate.py flags it NO_MARKER).
    """
    text = strip_reasoning_blocks(raw_text)
    text = text.replace("**" + FINAL_POST_MARKER + "**", FINAL_POST_MARKER)
    if FINAL_POST_MARKER in text:
        after = text.rsplit(FINAL_POST_MARKER, 1)[1]
        lines = [ln.strip() for ln in after.splitlines() if ln.strip()]
        post = lines[0] if lines else ""
        return post.strip().strip('*"“”\'`').strip()
    return NO_MARKER_PREFIX + text[-300:].strip()


# ---------------------------------------------------------------------------
# Calls
# ---------------------------------------------------------------------------
def generate_text(prompt: str, max_output_tokens: int, temperature: float = 1.0,
                  detailed_thinking_off: bool = None, use_extra_body: bool = None, model=None) -> str:
    """Single-turn call: sends one user prompt, returns the model's answer text."""
    return generate_messages([{"role": "user", "content": prompt}], max_output_tokens,
                             temperature, detailed_thinking_off, use_extra_body, model=model)


def generate_messages(messages: list, max_output_tokens: int, temperature: float = 1.0,
                      detailed_thinking_off: bool = None, use_extra_body: bool = None, model=None) -> str:
    """
    Multi-turn call (the belief check continues the agent's own conversation).
    Returns the answer text. Raises DailyQuotaExceeded, TransientRetriesExhausted
    or FatalAPIError; every caller catches all three and stops cleanly (data
    already saved is kept). Thread-safe.
    """
    from research.audit import ACTOR, begin_call, end_call
    if ACTOR.get() is None:
        raise FatalAPIError('Use audited_run.py; unaudited model calls are disabled in development.')
    spec = resolve_model(model)
    provider, label = spec["provider"], spec["label"]
    client = _client(provider)
    pacer = _pacers[provider]
    extra = spec.get("extra_body")
    use_toggle = USE_DETAILED_THINKING_OFF if detailed_thinking_off is None else detailed_thinking_off
    messages = list(messages)
    if use_toggle:
        messages = [{"role": "system", "content": "detailed thinking off"}] + messages
    where = f"{label} ({provider}: {spec['model']})"

    last_error = None
    for attempt in range(1, MAX_RETRIES_PER_MINUTE_LIMIT + 1):
        send_extra = (extra and label not in _extra_body_off) if use_extra_body is None \
            else (use_extra_body and extra)
        kwargs = dict(model=spec["model"], messages=messages, temperature=temperature,
                      max_tokens=max_output_tokens)
        if send_extra:
            kwargs["extra_body"] = extra
        call_id = begin_call({**kwargs, 'provider': provider,
                              'endpoint': PROVIDERS[provider]['base_url'], 'attempt': attempt})
        pacer.wait_turn()
        started = time.perf_counter()
        completed_record = False
        try:
            with pacer.slots:
                response = client.chat.completions.create(**kwargs)
            text = (response.choices[0].message.content or "").strip()
            usage = getattr(response, 'usage', None)
            usage = usage.model_dump() if hasattr(usage, 'model_dump') else usage
            reason = getattr(response.choices[0], 'finish_reason', None)
            end_call(call_id, text, {'elapsed_seconds': time.perf_counter()-started,
                     'usage': usage, 'finish_reason': reason,
                     'raw_response': response.model_dump(mode='json') if hasattr(response,'model_dump') else None,
                     'response_model': getattr(response, 'model', None),
                     'response_id': getattr(response, 'id', None)})
            completed_record = True
            if reason in {'length', 'content_filter'}:
                raise FatalAPIError(f'{where}: incomplete response ({reason}); audit record retained')
            if text:
                return text
            last_error = "empty response (reasoning may have used the whole token budget)"
            print(f"  [warn] {where}: empty response on attempt {attempt} -- retrying")
            continue

        except Exception as e:  # noqa: BLE001 -- classified below
            if not completed_record:
                end_call(call_id, error=f'{type(e).__name__}: {str(e)[:1000]}',
                         metadata={'elapsed_seconds': time.perf_counter()-started})
            if isinstance(e, FatalAPIError):
                raise
            error_text = str(e)
            if isinstance(e, openai.RateLimitError) or "429" in error_text:
                if _looks_like_long_term_quota_error(error_text):
                    raise DailyQuotaExceeded(
                        f"Daily/monthly quota reached for {where}. Wait for it to reset (often midnight "
                        f"UTC), or move this model's agents elsewhere only BEFORE a run starts. "
                        f"Original error: {error_text[:300]}")
            elif _looks_like_long_term_quota_error(error_text) and "insufficient" in error_text.lower():
                raise DailyQuotaExceeded(f"Quota/credits exhausted for {where}: {error_text[:300]}")

            if (isinstance(e, (openai.BadRequestError, openai.UnprocessableEntityError))
                    and send_extra and use_extra_body is None):
                raise FatalAPIError(f'{where}: inference options rejected; refusing silent option changes') from e

            if isinstance(e, _NON_RETRYABLE):
                hint = ""
                if isinstance(e, openai.NotFoundError):
                    hint = " The model id may have changed: run  python check_models.py  to list valid ids."
                elif isinstance(e, openai.PermissionDeniedError) and provider == "nvidia":
                    hint = " On build.nvidia.com, open this model's page and click 'Try API' once."
                raise FatalAPIError(f"{where}: {type(e).__name__}: {error_text[:300]}\n"
                                    f"Retrying won't fix this.{hint} Check the key in .env and config.py.")

            last_error = e
            wait = _extract_retry_after_seconds(e, error_text)
            if wait is None:
                wait = min(BASE_BACKOFF_SECONDS * (2 ** (attempt - 1)), 120)
            print(f"  [warn] {where}: call failed (attempt {attempt}/{MAX_RETRIES_PER_MINUTE_LIMIT}), "
                  f"waiting {wait:.1f}s: {error_text[:150]}")
            time.sleep(wait)

    raise TransientRetriesExhausted(
        f"{where}: call failed after {MAX_RETRIES_PER_MINUTE_LIMIT} attempts (not a long-term quota "
        f"issue). Usually temporary load -- wait a few minutes and re-run the same command. "
        f"Last error: {last_error}")
