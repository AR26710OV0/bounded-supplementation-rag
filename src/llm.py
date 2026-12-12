"""Hosted chat-model client: disk cache, adaptive rate limiting, judge fallback
and per-call cost logging (D11)."""
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

import common
import config

URL = config.API_URL
_lock = threading.Lock()
_last_call = 0.0
_MIN_INTERVAL = 0.6  # base serial interval; grows on HTTP 429 and decays on success
GEN_MODEL = config.GEN_MODEL
JUDGE_MODEL = config.JUDGE_MODEL


def gen_model():
    return GEN_MODEL


def judge_model():
    return JUDGE_MODEL


def _bump_interval():
    global _MIN_INTERVAL
    _MIN_INTERVAL = min(6.0, _MIN_INTERVAL * 1.6 + 0.4)


def _decay_interval():
    global _MIN_INTERVAL
    _MIN_INTERVAL = max(0.6, _MIN_INTERVAL * 0.92)


def _cache_path(model, messages, kwargs):
    key = hashlib.sha256(
        json.dumps({"m": model, "msg": messages, "kw": kwargs},
                   ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return os.path.join(common.CACHE, "llm", model.replace(".", "_"), key + ".json")


def chat(model, messages, max_tokens=2048, temperature=0.1, use_cache=True, meta=None):
    """Call the chat endpoint; serve from the disk cache when possible.

    HTTP 429 triggers adaptive back-off. If the judge model exhausts its
    retries, the call degrades to the generation model and the fallback is
    recorded in ``meta``.
    """
    kwargs = {"max_tokens": max_tokens, "temperature": temperature}
    cpath = _cache_path(model, messages, kwargs)
    if use_cache and os.path.exists(cpath):
        with open(cpath, "r", encoding="utf-8") as f:
            return json.load(f)["text"]

    body = json.dumps({"model": model, "messages": messages, **kwargs}).encode("utf-8")
    retries, last_err = 0, None
    global _last_call
    while retries < 10:
        with _lock:
            wait = _MIN_INTERVAL - (time.time() - _last_call)
            if wait > 0:
                time.sleep(wait)
            _last_call = time.time()
        req = urllib.request.Request(URL, data=body, headers={
            "Authorization": "Bearer " + common.api_key(),
            "Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                resp = json.loads(r.read().decode("utf-8"))
            dt = time.time() - t0
            usage = resp.get("usage", {})
            text = resp["choices"][0]["message"]["content"] or ""
            common.append_jsonl(os.path.join(common.DATA, "D11_cost_log.jsonl"), {
                "model": model, "latency_s": round(dt, 2),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "meta": meta or "", "ts": time.strftime("%Y-%m-%d %H:%M:%S")})
            if use_cache:
                os.makedirs(os.path.dirname(cpath), exist_ok=True)
                with open(cpath, "w", encoding="utf-8") as f:
                    json.dump({"text": text}, f, ensure_ascii=False)
            _decay_interval()
            return text
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code == 429:
                retries += 1
                _bump_interval()
                time.sleep(min(90, 5 * retries))
                continue
            if e.code in (500, 502, 503, 504):
                retries += 1
                time.sleep(min(60, 2 ** retries))
                continue
            raise
        except Exception as e:  # network timeouts and transient socket errors
            last_err = e
            retries += 1
            time.sleep(3)
    if model == JUDGE_MODEL:
        common.log("[llm] %s exhausted retries; falling back to %s (meta=%s)"
                   % (model, GEN_MODEL, meta))
        return chat(GEN_MODEL, messages, max_tokens=max_tokens,
                    temperature=temperature, use_cache=use_cache,
                    meta=dict(meta or {}, fallback=True))
    raise RuntimeError("LLM call exhausted retries: %s: %s" % (model, last_err))


def _sanitize_jsonish(text):
    """Fix common JSON slips in model output: [E8] -> [8], trailing commas."""
    text = re.sub(r"\bE(\d+)\b", r"\1", text)
    text = re.sub(r",\s*([}\]])", r"\1", text)
    return text


def extract_json(text):
    """Robustly extract a JSON object from model output (fences, prose, truncation)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = _sanitize_jsonish(text)
    m = re.search(r"```(?:json)?\s*(.+?)```", text, flags=re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    s = text.find("{")
    while s != -1:
        depth = 0
        for i in range(s, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[s:i + 1])
                    except Exception:
                        break
        s = text.find("{", s + 1)
    raise ValueError("could not extract JSON")
