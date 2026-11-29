"""MedGemma behind an OpenAI-compatible server (vLLM, Ollama, ...).

    export MEDGEMMA_BASE_URL=http://localhost:8000/v1
    export MEDGEMMA_MODEL=google/medgemma-27b-text-it
    export MEDGEMMA_API_KEY=not-needed-for-local

Optional:
    MEDGEMMA_MAX_TOKENS   output cap per call (default 2048)
    MEDGEMMA_GUIDED=1     vLLM only: force the answer letter with guided decoding
    MEDGEMMA_TIMEOUT      seconds per request (default 300)
    MEDGEMMA_REASONING    off: ask the provider not to use reasoning ("thinking")
                          tokens; low / medium / high: reasoning effort, for models
                          where reasoning is mandatory (then temperature is left to
                          the provider, which reasoning models require)
    MEDGEMMA_MAX_USD      stop the run once this many dollars have been spent
                          (needs a provider that reports cost, e.g. OpenRouter)
"""

import os
import re

from openai import OpenAI

from answer import stated_letter, text_of

TRUNCATED = 0 
CALLS = 0
PROMPT_TOKENS = 0
COMPLETION_TOKENS = 0
REASONING_TOKENS = 0
COST = 0.0   #dollars
_client = None
_guided_works = True


class BudgetExceeded(BaseException):
    """MEDGEMMA_MAX_USD has been spent."""


def _reasoning():
    return os.environ.get("MEDGEMMA_REASONING", "")


def _extra():
    """Provider options sent with every call."""
    mode = _reasoning()
    if mode == "off":
        return {"reasoning": {"enabled": False}}
    if mode in ("low", "medium", "high"):
        return {"reasoning": {"effort": mode}}
    return {}


def _sampling():
    """temperature 0, except for reasoning models, which only accept the default."""
    return {} if _reasoning() in ("low", "medium", "high") else {"temperature": 0.0}


def is_medgemma(model_info):
    return model_info is not None and "medgemma" in str(model_info).lower()


def model_name():
    return os.environ.get("MEDGEMMA_MODEL", "google/medgemma-27b-text-it")


def get_client():
    global _client
    if _client is None:
        base_url = os.environ.get("MEDGEMMA_BASE_URL")
        if not base_url:
            raise RuntimeError("MEDGEMMA_BASE_URL is not set. See the top of "
                               "medgemma_backend.py.")
        _client = OpenAI(
            base_url=base_url,
            api_key=os.environ.get("MEDGEMMA_API_KEY", "not-needed-for-local"),
            timeout=float(os.environ.get("MEDGEMMA_TIMEOUT", "300")),
        )
    return _client


def _count(response):
    global CALLS, PROMPT_TOKENS, COMPLETION_TOKENS, REASONING_TOKENS, COST
    CALLS += 1
    usage = getattr(response, "usage", None)
    if usage is not None:
        PROMPT_TOKENS += usage.prompt_tokens or 0
        COMPLETION_TOKENS += usage.completion_tokens or 0
        details = getattr(usage, "completion_tokens_details", None)
        REASONING_TOKENS += (getattr(details, "reasoning_tokens", 0) or 0) if details else 0
        COST += float(getattr(usage, "cost", 0) or 0)
    limit = os.environ.get("MEDGEMMA_MAX_USD")
    if limit and COST > float(limit):
        raise BudgetExceeded(f"spent ${COST:.2f}, limit ${float(limit):.2f}")


def chat_completion(messages):
    """One model call. Counts completions that were cut off at the token cap."""
    global TRUNCATED
    max_tokens = int(os.environ.get("MEDGEMMA_MAX_TOKENS", "2048"))
    extra = _extra()
    response = get_client().chat.completions.create(
        model=model_name(), messages=messages,
        max_tokens=max_tokens, **_sampling(),
        **({"extra_body": extra} if extra else {}),
    )
    _count(response)
    choice = response.choices[0]
    if choice.finish_reason == "length":
        TRUNCATED += 1
        print(f"[warn] completion hit max_tokens={max_tokens} "
              f"(truncated so far: {TRUNCATED})")
    return choice.message.content or ""


def pick_letter(decision, options):
    """Name the option a decision selects. Returns (letter, how).

    how is 'stated' (read directly from the text), 'model' (a short extra
    model call), 'unparsed' (the call returned no letter) or 'failed'.
    """
    letters = sorted(options)

    letter = stated_letter(decision, letters)
    if letter:
        return letter, "stated"

    text = text_of(decision).strip()
    menu = "\n".join(f"({L}) {options[L]}" for L in letters)
    prompt = (
        f"A medical panel reached this conclusion:\n\n{text}\n\n"
        f"The answer choices were:\n{menu}\n\n"
        "Which option does the conclusion select? Report what the conclusion "
        "already says; do not re-evaluate the case. "
        f"Reply with one letter ({', '.join(letters)}) and nothing else."
    )
    def ask(extra):
        body = {**_extra(), **extra.get("extra_body", {})}
        cap = 2048 if _reasoning() in ("low", "medium", "high") else 8
        response = get_client().chat.completions.create(
            model=model_name(), max_tokens=cap, **_sampling(),
            messages=[{"role": "user", "content": prompt}],
            **({"extra_body": body} if body else {}),
        )
        _count(response)
        return response.choices[0].message.content or ""

    global _guided_works
    try:
        if os.environ.get("MEDGEMMA_GUIDED") == "1" and _guided_works:
            try:
                reply = ask({"extra_body": {"guided_choice": letters}})
            except Exception:
                _guided_works = False
                print("[warn] server rejected guided_choice; asking without it")
                reply = ask({})
        else:
            reply = ask({})
    except BudgetExceeded:
        raise
    except Exception as error:
        print(f"[warn] pick_letter call failed: {error}")
        return None, "failed"

    match = re.search(rf"\b([{''.join(letters)}])\b", reply.strip().upper())
    if match:
        return match.group(1), "model"
    print(f"[warn] pick_letter got no letter from: {reply!r}")
    return None, "unparsed"
