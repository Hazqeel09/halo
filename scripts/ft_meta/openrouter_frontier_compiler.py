#!/usr/bin/env python
"""Budget-capped, disk-cached OpenRouter frontier compiler, atomic Fork-SDPO hint miner, and Layer-5 semantic
paraphrase contamination auditor (reads OPENROUTER_API_KEY strictly from runtime env; never logs secrets)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.ft_meta.audit_contamination import ContaminationAuditor, is_post_cutoff_date  # noqa: E402
from scripts.ft_meta.build_v8_broad_corpus import is_text_self_contained  # noqa: E402
from scripts.ft_meta.eval_glimmer_suite import run_python_script  # noqa: E402
from scripts.ft_meta.mill_verifier_gate import run_minimill_gate  # noqa: E402
from scripts.ft_meta.probe_sd_calibrator import sanitize_zero_hindsight_diagnostic  # noqa: E402

OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
DEFAULT_COMPILER_MODEL = "deepseek/deepseek-v4.1-flash-1017"
MAX_SDPO_HINT_WORDS = 48

_THINK_STRIP_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)


@dataclass
class OpenRouterBudgetLedger:
    """Hard USD spending cap and disk-cache accounting preventing accidental credit exhaustion."""

    max_usd: float = 15.0
    spent_usd: float = 0.0
    cache_hits: int = 0
    api_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_usd) or self.max_usd < 0.0:
            raise ValueError(f"max_usd must be finite and >= 0, got {self.max_usd}")

    def can_spend(self, estimated_usd: float = 0.01) -> bool:
        with self._lock:
            return self.spent_usd + max(0.0, float(estimated_usd)) <= self.max_usd + 1e-12

    def record(
        self,
        *,
        task: str,
        model: str,
        cost_usd: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached: bool = False,
    ) -> None:
        with self._lock:
            if cached:
                self.cache_hits += 1
            else:
                c = max(0.0, float(cost_usd)) if math.isfinite(cost_usd) else 0.0
                self.spent_usd += c
                self.api_calls += 1
                self.prompt_tokens += max(0, int(prompt_tokens))
                self.completion_tokens += max(0, int(completion_tokens))
            self.events.append(
                {
                    "task": task,
                    "model": model,
                    "cached": cached,
                    "cost_usd": 0.0 if cached else round(float(cost_usd), 6),
                    "prompt_tokens": int(prompt_tokens),
                    "completion_tokens": int(completion_tokens),
                }
            )

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_usd": round(self.max_usd, 4),
                "spent_usd": round(self.spent_usd, 6),
                "remaining_usd": round(max(0.0, self.max_usd - self.spent_usd), 6),
                "api_calls": self.api_calls,
                "cache_hits": self.cache_hits,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
            }


def _http_json(
    url: str,
    *,
    api_key: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 60.0,
    max_retries: int = 4,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/whitecircle/halo",
        "X-Title": "Halo-Muse-Glimmer-Compiler",
    }
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    method = "POST" if payload is not None else "GET"
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"OpenRouter request to {url} exhausted retries.")


def fetch_openrouter_account_and_models(*, api_key: str) -> dict[str, Any]:
    """Zero-cost read-only metadata probe returning remaining credits and frontier model pricing."""
    auth = _http_json(f"{OPENROUTER_API_BASE}/auth/key", api_key=api_key, timeout=20.0)
    models_resp = _http_json(f"{OPENROUTER_API_BASE}/models", api_key=api_key, timeout=30.0)
    interesting_prefixes = (
        "anthropic/claude",
        "google/gemini-2.5",
        "google/gemini-3",
        "openai/gpt-5",
        "openai/o3",
        "openai/o4",
        "deepseek/deepseek",
        "qwen/qwen3",
        "meta-llama/",
        "meta-models/",
        "meta/",
    )
    catalog: list[dict[str, Any]] = []
    for m in models_resp.get("data") or []:
        mid = str(m.get("id") or "")
        if any(mid.startswith(p) for p in interesting_prefixes):
            pr = m.get("pricing") or {}
            try:
                p_in = float(pr.get("prompt") or 0.0) * 1e6
                p_out = float(pr.get("completion") or 0.0) * 1e6
            except (TypeError, ValueError):
                p_in, p_out = 0.0, 0.0
            catalog.append(
                {
                    "id": mid,
                    "context_length": m.get("context_length"),
                    "usd_per_1m_in": round(p_in, 4),
                    "usd_per_1m_out": round(p_out, 4),
                }
            )
    key_data = dict(auth.get("data") or {})
    # Never echo label/key strings that might leak sensitive metadata; return strictly numeric budget fields.
    return {
        "limit_usd": key_data.get("limit"),
        "usage_usd": key_data.get("usage"),
        "limit_remaining_usd": key_data.get("limit_remaining"),
        "is_free_tier": key_data.get("is_free_tier"),
        "n_matching_frontier_models": len(catalog),
        "frontier_models": sorted(catalog, key=lambda x: (x["usd_per_1m_in"], x["id"]))[:40],
    }


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    cleaned = _THINK_STRIP_RE.sub("", raw_text or "").strip()
    m = _JSON_FENCE_RE.search(cleaned)
    cand = m.group(1).strip() if m else cleaned
    start = cand.find("{")
    end = cand.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(cand[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def sanitize_atomic_sdpo_hint(
    raw_hint: str,
    *,
    max_words: int = MAX_SDPO_HINT_WORDS,
    forbidden_answer: str | None = None,
) -> str:
    """Strip CoT channels, code fences, nested ``\\boxed{...}``, and answer leaks so Fork-SDPO gets atomic hints."""
    return sanitize_zero_hindsight_diagnostic(raw_hint, forbidden_answer=forbidden_answer, max_words=max_words)


def chat_complete_cached(
    *,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    ledger: OpenRouterBudgetLedger,
    task: str,
    cache_dir: Path | None = None,
    max_tokens: int = 512,
    temperature: float = 0.0,
    estimated_cost_usd: float = 0.005,
    reasoning_enabled: bool = False,
    response_format: dict[str, Any] | None = None,
) -> str:
    """Execute one budget-gated, SHA-256 disk-cached OpenRouter chat completion."""
    req_sig = hashlib.sha256(
        json.dumps(
            {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "t": temperature,
                "reasoning": bool(reasoning_enabled),
                "rf": response_format,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:28]
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cp = cache_dir / f"{req_sig}.json"
        if cp.exists():
            try:
                cached = json.loads(cp.read_text(encoding="utf-8"))
                cached_content = str(cached.get("content") or "")
            except (OSError, json.JSONDecodeError):
                cached_content = ""
            # Never serve a poisoned empty cache entry; treat as a miss and refetch cleanly.
            if cached_content.strip():
                ledger.record(task=task, model=model, cost_usd=0.0, cached=True)
                return cached_content
    if not ledger.can_spend(estimated_cost_usd):
        raise RuntimeError(
            f"OpenRouter budget cap reached ({ledger.spent_usd:.4f}/{ledger.max_usd:.4f} USD); refusing further spend."
        )
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "reasoning": {"enabled": bool(reasoning_enabled)},
    }
    if response_format is not None:
        body["response_format"] = response_format
    resp = _http_json(f"{OPENROUTER_API_BASE}/chat/completions", api_key=api_key, payload=body)
    content = str(((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
    usage = resp.get("usage") or {}
    p_tok = int(usage.get("prompt_tokens") or 0)
    c_tok = int(usage.get("completion_tokens") or 0)
    cost = float(usage.get("cost") or ((p_tok * 0.5 + c_tok * 2.0) / 1e6))
    ledger.record(task=task, model=model, cost_usd=cost, prompt_tokens=p_tok, completion_tokens=c_tok, cached=False)
    if cache_dir is not None and content.strip():
        cp = cache_dir / f"{req_sig}.json"
        tmp = cp.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(
            json.dumps({"model": model, "task": task, "content": content}, ensure_ascii=False), encoding="utf-8"
        )
        os.replace(tmp, cp)
    return content


def validate_compiled_verifier_item(
    item: dict[str, Any],
    *,
    auditor: ContaminationAuditor | None = None,
    gram5_threshold: float = 0.30,
) -> tuple[bool, str]:
    """Verify a compiled RLVR item is self-contained, executable (if code), and 4-layer zero-contaminated.

    Notice we NEVER train on frontier model CoT — only on verified problem + deterministic programmatic checker!
    """
    problem = str(item.get("problem") or "").strip()
    verifier = str(item.get("verifier") or "").strip()
    if not is_text_self_contained(problem):
        return False, "rejected: not self-contained or references diagram/figure"
    if auditor is not None:
        chk = auditor.check_text(problem, gram5_threshold=gram5_threshold)
        if chk["contaminated"]:
            return False, f"rejected: contaminated ({chk['matched_split']})"
    if verifier == "python_exec":
        ref_code = str(item.get("reference_code") or "").strip()
        tests = list(item.get("tests") or [])
        if not ref_code or len(tests) < 3:
            return False, "rejected: python_exec requires reference_code and >= 3 tests"
        fn_match = re.search(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", ref_code, flags=re.MULTILINE)
        if fn_match is None or fn_match.group(1) not in problem:
            return False, "rejected: python_exec problem must explicitly specify the tested function name"
        if not run_python_script(f"{ref_code}\n\n" + "\n".join(str(t) for t in tests) + "\n", timeout_sec=3.0):
            return False, "rejected: reference_code failed its own unit tests"
    elif verifier == "math_symbolic":
        ans = str(item.get("answer") or "").strip()
        if not ans or len(ans) > 64 or "=" in ans or len(ans.split()) > 3:
            return False, f"rejected: non-canonical verbose/equation math answer {ans[:40]!r}"
        # Reject trailing unit strings (e.g. '4.27 kJ/s', '2.5 m/s^2') that cause math_equal false negatives!
        if re.search(r"[\d\)\]]\s+[A-Za-z%/µ°Ω]+", ans):
            return False, f"rejected: math answer contains trailing units ({ans[:40]!r}); units belong in problem text"
    else:
        return False, f"rejected: unsupported compiled verifier {verifier!r}"
    return True, "ok"


def compile_textbook_rl_item(
    raw_markdown: str,
    *,
    source_url: str,
    domain: str,
    published_date: str | None,
    api_key: str,
    ledger: OpenRouterBudgetLedger,
    model: str = DEFAULT_COMPILER_MODEL,
    cache_dir: Path | None = None,
    auditor: ContaminationAuditor | None = None,
) -> dict[str, Any] | None:
    """Compile one self-contained quantitative STEM/code RLVR item + programmatic verifier from Firecrawl markdown."""
    if not raw_markdown or len(raw_markdown.strip()) < 120:
        return None
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict STEM & code verifiable-problem compiler. Extract ONE self-contained, figure-free "
                "quantitative or Python algorithmic problem grounded strictly in the provided source excerpt. "
                "Return ONLY JSON with keys: problem (str), verifier ('math_symbolic'|'python_exec'), answer (str), "
                "reference_code (str, for python_exec else ''), tests (list[str] of >=3 adversarial assert statements "
                "for python_exec else []). For math_symbolic, specify any required units explicitly in the problem text "
                "(e.g. 'in kJ/s') and set answer strictly to the UNIT-FREE bare scalar or symbolic expression only "
                "(e.g. '4.27', '3/4', 'pi^2/6', '42') — never include units, '=' or prose. For python_exec, state the "
                "exact Python function signature `def <name>(...)` in problem so tests match it. Never output CoT."
            ),
        },
        {"role": "user", "content": f"Source URL: {source_url}\nExcerpt:\n{raw_markdown[:6000]}"},
    ]
    raw = chat_complete_cached(
        api_key=api_key,
        model=model,
        messages=messages,
        ledger=ledger,
        task="compile_textbook_rl",
        cache_dir=cache_dir,
        max_tokens=1024,
        temperature=0.0,
        reasoning_enabled=False,
        response_format={"type": "json_object"},
    )
    parsed = _extract_json_object(raw)
    if parsed is None:
        return None
    ok, _reason = validate_compiled_verifier_item(parsed, auditor=auditor)
    if not ok:
        return None
    # MiniMax-M4 Sec. 6.1 MiniMill Mechanical Gate BEFORE stripping reference_code: Ref x2 == 1, No-op == 0,
    # single-requirement traps == 0 (FP suppression), valid alternatives == 1 (FN suppression), zero answer leak.
    mill_cand = {
        "verifier": parsed["verifier"],
        "problem": str(parsed["problem"]).strip(),
        "answer": str(parsed.get("answer") or "").strip(),
        "tests": list(parsed.get("tests") or []),
        "reference_solution": str(parsed.get("reference_code") or "").strip(),
    }
    if not run_minimill_gate(mill_cand, timeout_sec=2.5).passed:
        return None
    # Strip reference_code before storing final RLVR prompt (kept strictly for verification, never off-policy SFT!).
    return {
        "domain": domain,
        "effort": "medium",
        "verifier": parsed["verifier"],
        "problem": str(parsed["problem"]).strip(),
        "answer": str(parsed.get("answer") or "").strip(),
        "tests": list(parsed.get("tests") or []),
        "source_url": source_url,
        "published_date": published_date,
        "post_cutoff_verified": is_post_cutoff_date(published_date),
        "split_group": f"web_url:{hashlib.sha256(source_url.encode('utf-8')).hexdigest()[:16]}",
        "compiler_model": model,
        "minimill_verified": True,
    }


def parse_multi_compiled_items(
    raw_text: str,
    *,
    source_url: str,
    domain: str,
    published_date: str | None,
    model: str,
    auditor: ContaminationAuditor | None = None,
    max_items: int = 3,
) -> list[dict[str, Any]]:
    """Parse up to ``max_items`` JSON verifiable items from one compiler response and gate EACH via MiniMill."""
    obj = _extract_json_object(raw_text)
    if obj is None:
        return []
    raw_list = obj.get("items") if isinstance(obj.get("items"), list) else [obj]
    out: list[dict[str, Any]] = []
    seen_p: set[str] = set()
    for cand in raw_list[: max(1, int(max_items))]:
        if not isinstance(cand, dict):
            continue
        ok, _ = validate_compiled_verifier_item(cand, auditor=auditor)
        if not ok:
            continue
        prob = str(cand["problem"]).strip()
        pl = prob.lower()
        if pl in seen_p:
            continue
        mill_cand = {
            "verifier": cand["verifier"],
            "problem": prob,
            "answer": str(cand.get("answer") or "").strip(),
            "tests": list(cand.get("tests") or []),
            "reference_solution": str(cand.get("reference_code") or "").strip(),
        }
        if not run_minimill_gate(mill_cand, timeout_sec=2.5).passed:
            continue
        seen_p.add(pl)
        out.append(
            {
                "domain": domain,
                "effort": "medium",
                "verifier": cand["verifier"],
                "problem": prob,
                "answer": str(cand.get("answer") or "").strip(),
                "tests": list(cand.get("tests") or []),
                "source_url": source_url,
                "published_date": published_date,
                "post_cutoff_verified": is_post_cutoff_date(published_date),
                "split_group": f"web_url:{hashlib.sha256(source_url.encode('utf-8')).hexdigest()[:16]}",
                "compiler_model": model,
                "minimill_verified": True,
            }
        )
    return out


def compile_multi_items_from_doc(
    raw_markdown: str,
    *,
    source_url: str,
    domain: str,
    published_date: str | None,
    api_key: str,
    ledger: OpenRouterBudgetLedger,
    model: str = DEFAULT_COMPILER_MODEL,
    cache_dir: Path | None = None,
    auditor: ContaminationAuditor | None = None,
    max_items: int = 3,
) -> list[dict[str, Any]]:
    """Compile up to 3 distinct, self-contained, MiniMill-verified RLVR items from one rich document in a single call."""
    if not raw_markdown or len(raw_markdown.strip()) < 200:
        return []
    messages = [
        {
            "role": "system",
            "content": (
                f"You are a strict STEM, engineering, finance, and code verifiable-problem compiler. Extract UP TO "
                f"{int(max_items)} distinct, self-contained, figure-free quantitative or Python algorithmic problems "
                'grounded strictly in the provided excerpt. Return ONLY JSON: {"items": [ ... ]}, where each item '
                "has keys: problem (str), verifier ('math_symbolic'|'python_exec'), answer (str), reference_code (str, "
                "for python_exec else ''), tests (list[str] of >=3 adversarial assert statements for python_exec else "
                "[]). For math_symbolic, state any required units explicitly in the problem text (e.g. 'in kJ/s', "
                "'in percent') and set answer strictly to the UNIT-FREE bare scalar or exact symbolic expression ONLY "
                "(e.g. '4.27', '3/4', 'pi^2/6', '42') — NEVER include units, '=' or prose in answer. For python_exec, "
                "state the exact Python function signature `def <name>(...)` verbatim in problem so tests call it. "
                "Never reference 'problem 1' or external figures. Never output CoT."
            ),
        },
        {"role": "user", "content": f"Source URL: {source_url}\nExcerpt:\n{raw_markdown[:8000]}"},
    ]
    raw = chat_complete_cached(
        api_key=api_key,
        model=model,
        messages=messages,
        ledger=ledger,
        task="compile_multi_rl",
        cache_dir=cache_dir,
        max_tokens=2048,
        temperature=0.0,
        reasoning_enabled=False,
        response_format={"type": "json_object"},
    )
    return parse_multi_compiled_items(
        raw,
        source_url=source_url,
        domain=domain,
        published_date=published_date,
        model=model,
        auditor=auditor,
        max_items=max_items,
    )


def parse_compiled_atem_tool_dag(
    raw_text: str,
    *,
    source_url: str,
    domain: str,
    published_date: str | None,
    model: str,
    auditor: ContaminationAuditor | None = None,
) -> dict[str, Any] | None:
    """Parse one real-API multi-step <atem:function_calls> DAG task from compiler JSON and gate via MiniMill."""
    obj = _extract_json_object(raw_text)
    if obj is None:
        return None
    prob = str(obj.get("problem") or "").strip()
    calls = obj.get("expected_calls")
    if not prob or not isinstance(calls, list) or not (2 <= len(calls) <= 4):
        return None
    if not is_text_self_contained(prob):
        return None
    if auditor is not None and auditor.check_text(prob, gram5_threshold=0.30)["contaminated"]:
        return None
    norm_calls: list[dict[str, Any]] = []
    for c in calls:
        if not isinstance(c, dict) or not str(c.get("name") or "").strip():
            return None
        cname = str(c["name"]).strip()
        if cname not in prob:
            return None
        req = c.get("required")
        if not isinstance(req, dict) or not req:
            return None
        clean_req: dict[str, Any] = {}
        for rk, rv in req.items():
            # Reject long query blobs / multi-line strings / nested JSON objects that cause exact-match false negatives
            if isinstance(rv, (dict, list)) or rv is None:
                return None
            sv = str(rv)
            if not sv.strip() or len(sv) > 48 or "\n" in sv or "{" in sv or "}" in sv:
                return None
            clean_req[str(rk).strip()] = rv
        norm_calls.append({"name": cname, "required": clean_req})
    item = {
        "domain": domain,
        "effort": "medium" if len(norm_calls) >= 2 else "low",
        "verifier": "atem_tool_dag",
        "problem": prob,
        "answer": json.dumps({"expected_calls": norm_calls}, sort_keys=True),
        "source_url": source_url,
        "published_date": published_date,
        "post_cutoff_verified": is_post_cutoff_date(published_date),
        "split_group": f"web_url:{hashlib.sha256(source_url.encode('utf-8')).hexdigest()[:16]}",
        "compiler_model": model,
        "minimill_verified": True,
    }
    if not run_minimill_gate(item, timeout_sec=2.0).passed:
        return None
    return item


def compile_atem_tool_dag_from_doc(
    raw_markdown: str,
    *,
    source_url: str,
    domain: str = "mega_atem_tool_schemas",
    published_date: str | None = None,
    api_key: str,
    ledger: OpenRouterBudgetLedger,
    model: str = DEFAULT_COMPILER_MODEL,
    cache_dir: Path | None = None,
    auditor: ContaminationAuditor | None = None,
) -> dict[str, Any] | None:
    """Compile a real OpenAPI/MCP/Cloud API doc into a deterministic 2-4 step <atem:function_calls> error-recovery DAG."""
    if not raw_markdown or len(raw_markdown.strip()) < 200:
        return None
    messages = [
        {
            "role": "system",
            "content": (
                "You compile real API / MCP documentation into ONE challenging, deterministic 2-to-4-step tool-calling "
                "task using Muse <atem:function_calls> XML format with an explicit recoverable error scenario (HTTP 429 "
                "Retry-After backoff, cursor pagination, idempotency 409 conflict, or ETag 412 precondition failure). "
                "CRITICAL: In `problem`, provide the concise Available Tools schema (exact tool names + parameter names "
                "and types) + a realistic user objective + prior HTTP/API error payload so the model must DEDUCE the "
                "exact sequence of 2-4 calls and parameter values without being told which calls to run verbatim. Every "
                "value in `required` MUST be a short atomic scalar (ID, cursor, enum, number, or bool, <= 40 chars, NO "
                "GraphQL/SQL query strings or nested JSON objects). Return ONLY JSON: "
                '{"problem": str, "expected_calls": [{"name": str, "required": {param: atomic_scalar}}, ...]}. '
                "Never output chain-of-thought."
            ),
        },
        {"role": "user", "content": f"API Doc URL: {source_url}\nExcerpt:\n{raw_markdown[:6000]}"},
    ]
    raw = chat_complete_cached(
        api_key=api_key,
        model=model,
        messages=messages,
        ledger=ledger,
        task="compile_atem_dag",
        cache_dir=cache_dir,
        max_tokens=1280,
        temperature=0.0,
        reasoning_enabled=False,
        response_format={"type": "json_object"},
    )
    return parse_compiled_atem_tool_dag(
        raw,
        source_url=source_url,
        domain=domain,
        published_date=published_date,
        model=model,
        auditor=auditor,
    )


def mine_atomic_sdpo_hint(
    *,
    problem: str,
    failed_attempt: str,
    verifier_error: str,
    api_key: str,
    ledger: OpenRouterBudgetLedger,
    model: str = DEFAULT_COMPILER_MODEL,
    cache_dir: Path | None = None,
    forbidden_answer: str | None = None,
) -> str:
    """Produce a terse <=48-word atomic failure diagnostic for Muse-Glimmer's own Fork-SDPO self-teacher (zero CoT)."""
    messages = [
        {
            "role": "system",
            "content": (
                "Return ONE terse diagnostic sentence (<= 35 words) identifying the single concrete error or missing "
                "edge case in the failed attempt. Do NOT write a full solution or chain-of-thought."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Problem:\n{problem[:1500]}\n\nFailed attempt:\n{failed_attempt[:1500]}\n\n"
                f"Verifier diagnostic: {verifier_error[:300]}"
            ),
        },
    ]
    raw = chat_complete_cached(
        api_key=api_key,
        model=model,
        messages=messages,
        ledger=ledger,
        task="mine_sdpo_hint",
        cache_dir=cache_dir,
        max_tokens=128,
        temperature=0.0,
        reasoning_enabled=False,
    )
    return sanitize_atomic_sdpo_hint(raw, max_words=MAX_SDPO_HINT_WORDS, forbidden_answer=forbidden_answer)


def layer5_semantic_paraphrase_audit(
    *,
    train_text: str,
    sealed_text: str,
    api_key: str,
    ledger: OpenRouterBudgetLedger,
    model: str = DEFAULT_COMPILER_MODEL,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Layer-5 semantic paraphrase contamination check for borderline Train vs Sealed pairs clearing lexical gates."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a benchmark contamination auditor. Decide whether Item A and Item B ask the same underlying "
                "problem (including rewordings, variable renames, or minor constant rescaling). Return ONLY JSON: "
                '{"same_problem": true|false, "confidence": 0.0-1.0, "reason": "<= 20 words"}.'
            ),
        },
        {
            "role": "user",
            "content": f"Item A (Train):\n{train_text[:1500]}\n\nItem B (Sealed Eval):\n{sealed_text[:1500]}",
        },
    ]
    try:
        raw = chat_complete_cached(
            api_key=api_key,
            model=model,
            messages=messages,
            ledger=ledger,
            task="layer5_semantic_audit",
            cache_dir=cache_dir,
            max_tokens=160,
            temperature=0.0,
            reasoning_enabled=False,
            response_format={"type": "json_object"},
        )
    except Exception as exc:
        # Fail closed on budget exhaustion or API failure so borderline leaks are NEVER silently admitted!
        return {
            "same_problem": True,
            "confidence": 1.0,
            "fail_closed": True,
            "reason": f"budget_or_api_fail_closed: {str(exc)[:120]}",
        }
    parsed = _extract_json_object(raw) or {
        "same_problem": True,
        "confidence": 1.0,
        "fail_closed": True,
        "reason": "unparseable_fail_closed",
    }
    return {
        "same_problem": bool(parsed.get("same_problem", True)),
        "confidence": float(parsed.get("confidence", 1.0)),
        "fail_closed": bool(parsed.get("fail_closed", False)),
        "reason": str(parsed.get("reason") or "")[:160],
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Budget-capped OpenRouter frontier compiler and Layer-5 semantic auditor.")
    p.add_argument(
        "--probe_models", action="store_true", help="Zero-cost probe of credit balance and frontier models."
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY environment variable is required.")
    if args.probe_models:
        print(json.dumps(fetch_openrouter_account_and_models(api_key=api_key), indent=2))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
