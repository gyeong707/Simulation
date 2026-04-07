from __future__ import annotations

import json
import os
import re
import threading
from typing import Any

from config import CONFIG

_GEN = CONFIG["generation"]
_LLM = CONFIG.get("llm") or {}
_PROVIDER = (_LLM.get("provider") or "local").lower().strip()

_model = None
_tokenizer = None
_model_lock = threading.Lock()
_load_event = threading.Event()
_load_error: str | None = None
_openai_client: Any = None

#------------------------------------------------------------------------------#

def _resolved_model_name() -> str: # model name 로드 
    if _PROVIDER == "openai":
        return (
            str(_LLM.get("model") or "gpt-4o-mini")
        )
    elif _PROVIDER == "local":
        return str(_LLM.get("model") or "Qwen/Qwen3-8B")
    else:
        raise ValueError(f"Unknown provider: {_PROVIDER}")


def get_display_model_name() -> str: # model name (e.g., gpt-4o-mini, Qwen3-8B) 출력 
    return _resolved_model_name()


def get_provider() -> str: # provider (openai or local)출력 
    return _PROVIDER


def get_status() -> dict[str, Any]: # model loading status 출력 
    return {
        "loaded": _load_event.is_set() and _load_error is None, # threading.Event() 객체 내장 함수 
        "loading": not _load_event.is_set(),
        "error": _load_error,
        "provider": _PROVIDER,
        "model": get_display_model_name(),
    }


def _init_openai() -> None: # load openai model (api key)
    global _load_error
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        _load_error = "OPENAI_API_KEY is missing; add it to .env"
    else:
        _load_error = None
    _load_event.set()


def _load_local_model() -> None: # load local model 
    global _model, _tokenizer, _load_error
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        name = _resolved_model_name()
        print(f"[INFO] Loading local model {name} ...")
        _tokenizer = AutoTokenizer.from_pretrained(name) # load tokenizer

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        device_map = "auto" if torch.cuda.is_available() else "cpu"

        _model = AutoModelForCausalLM.from_pretrained( # load model (local llm from huggingface)
            name,
            torch_dtype=dtype,
            device_map=device_map,
        )
        print(f"[INFO] Model loaded on device: {device_map}")
    except Exception as e:
        _load_error = str(e)
        print(f"[ERROR] Model loading failed: {e}")
    finally:
        _load_event.set()


#------------------------------------------------------------------------------#


def _should_log_openai_response() -> bool:
    v = os.environ.get("SIM_LOG_OPENAI", "").strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    return bool((CONFIG.get("debug") or {}).get("log_openai_response", False))


def _openai_timeout_seconds() -> float:
    o = _LLM.get("openai") or {}
    if os.environ.get("OPENAI_TIMEOUT", "").strip():
        return float(os.environ["OPENAI_TIMEOUT"])
    return float(o.get("timeout_seconds", 600))


def _get_openai_client():
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI

        kw: dict[str, Any] = {
            "api_key": os.environ["OPENAI_API_KEY"],
            "timeout": _openai_timeout_seconds(),
        }
        base = os.environ.get("OPENAI_BASE_URL", "").strip()
        if base:
            kw["base_url"] = base
        _openai_client = OpenAI(**kw)
    return _openai_client


def _message_content_text(msg: Any) -> str:
    """Normalize message.content (str or list of parts for some models)."""
    c = getattr(msg, "content", None)
    if c is None:
        return ""
    if isinstance(c, str):
        return c.strip()
    if isinstance(c, list):
        parts: list[str] = []
        for p in c:
            if isinstance(p, dict):
                if p.get("type") == "text" and "text" in p:
                    parts.append(str(p["text"]))
                elif "text" in p:
                    parts.append(str(p["text"]))
            elif hasattr(p, "text"):
                parts.append(str(getattr(p, "text", "")))
        return "".join(parts).strip()
    return str(c).strip()


def _log_openai_response_object(resp: Any) -> None:
    """Print full API response to stdout when logging is enabled."""
    if not _should_log_openai_response():
        return
    print("========== OpenAI response ==========", flush=True)
    try:
        data = resp.model_dump() if hasattr(resp, "model_dump") else resp
        print(json.dumps(data, ensure_ascii=False, default=str, indent=2), flush=True)
    except Exception as e:
        print(f"[OpenAI] could not serialize response: {e}\n{resp!r}", flush=True)
    print("========== /OpenAI response ==========", flush=True)


def _openai_uses_max_completion_tokens(model: str) -> bool:
    """gpt-5.x / o-series 등은 max_tokens 대신 max_completion_tokens를 요구한다."""
    o_cfg = (_LLM.get("openai") or {})
    mode = o_cfg.get("use_max_completion_tokens", "auto")
    if mode is True:
        return True
    if mode is False:
        return False
    m = model.lower()
    return (
        "gpt-5" in m
        or m.startswith("o1")
        or m.startswith("o3")
        or m.startswith("o4")
    )


def _openai_reasoning_style_model(model: str) -> bool:
    m = model.lower()
    return (
        "gpt-5" in m
        or m.startswith("o1")
        or m.startswith("o3")
        or m.startswith("o4")
    )


def _effective_openai_output_limit(model: str, requested: int) -> int:
    o_cfg = _LLM.get("openai") or {}
    if not _openai_reasoning_style_model(model):
        return requested
    floor = int(o_cfg.get("reasoning_completion_floor", 512))
    return max(requested, floor)


def _chat_openai(messages: list[dict], max_new_tokens: int) -> str:
    client = _get_openai_client()
    model = _resolved_model_name()
    use_mct = _openai_uses_max_completion_tokens(model)
    limit = _effective_openai_output_limit(model, max_new_tokens)
    o_cfg = _LLM.get("openai") or {}

    def _call(use_completion_tokens: bool):
        kw: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": float(_GEN["temperature"]),
            "top_p": float(_GEN["top_p"]),
        }
        reff = o_cfg.get("reasoning_effort")
        if reff and _openai_reasoning_style_model(model):
            kw["reasoning_effort"] = reff
        if use_completion_tokens:
            kw["max_completion_tokens"] = limit
        else:
            kw["max_tokens"] = limit
        return client.chat.completions.create(**kw)

    try:
        resp = _call(use_mct)
    except Exception as e:
        err = str(e).lower()
        if "max_completion_tokens" in err and not use_mct:
            resp = _call(True)
        elif "max_tokens" in err and use_mct and "unsupported" in err:
            resp = _call(False)
        else:
            raise
    _log_openai_response_object(resp)
    if not getattr(resp, "choices", None):
        return ""
    return _message_content_text(resp.choices[0].message)


def _chat_local(messages: list[dict], max_new_tokens: int) -> str:
    import torch

    _load_event.wait()
    if _load_error:
        raise RuntimeError(f"Model not available: {_load_error}")

    try:
        text = _tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        text = _tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    device = next(_model.parameters()).device
    inputs = _tokenizer(text, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    gen_kw = {
        "max_new_tokens": max_new_tokens,
        "do_sample": bool(_GEN.get("do_sample", True)),
        "temperature": float(_GEN["temperature"]),
        "top_p": float(_GEN["top_p"]),
        "pad_token_id": (
            _tokenizer.pad_token_id
            or _tokenizer.eos_token_id
        ),
    }

    with _model_lock:
        with torch.no_grad():
            out = _model.generate(**inputs, **gen_kw)

    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    resp = _tokenizer.decode(new_tokens, skip_special_tokens=True)
    resp = re.sub(r"<think>.*?</think>", "", resp, flags=re.DOTALL).strip()
    return resp


def chat(messages: list[dict], max_new_tokens: int | None = None) -> str:
    if max_new_tokens is None:
        max_new_tokens = int(_GEN["default_max_new_tokens"])

    if _PROVIDER == "openai":
        _load_event.wait()
        if _load_error:
            raise RuntimeError(_load_error)
        return _chat_openai(messages, max_new_tokens)

    return _chat_local(messages, max_new_tokens)


def _bootstrap() -> None: # 앱 시작 시 자동 수행: model loading
    global _load_error
    if _PROVIDER == "openai":
        _init_openai()
    elif _PROVIDER == "local":
        threading.Thread(target=_load_local_model, daemon=True).start()
    else:
        _load_error = (
            f"Unknown llm.provider: {_PROVIDER!r}; use \"local\" or \"openai\""
        )
        _load_event.set()

_bootstrap()
