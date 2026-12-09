#!/usr/bin/env python
"""MiniMill agent-free Mechanical Gate (MiniMax-M4 Sec. 6.1, Fig. 15) verifying Reference x2 == 1, No-op == 0,
Single-Requirement Traps == 0 (FP suppression), Valid Alternatives == 1 (FN suppression), zero answer leakage,
and >= 60% broad-backbone co-training mix enforcement before any RL task enters the training pool."""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

from scripts.ft_meta.build_v8_broad_corpus import (
    is_text_self_contained,
    verify_v8_completion,
)
from scripts.ft_meta.eval_glimmer_suite import (
    SUPPORTED_IFEVAL_IDS,
    extract_boxed,
    extract_mcq_letter,
    extract_python_code,
    math_equal,
    run_python_script,
)

_EXPLICIT_ANSWER_LEAK_RE = re.compile(
    r"(?:the\s+(?:final\s+)?answer\s+is|answer\s*[:=])\s*(?:\\?boxed\{)?([^\}\n]{1,40})\}?",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class MiniMillReport:
    """Deterministic audit verdict produced by the agent-free MiniMill Mechanical Gate."""

    passed: bool
    status: str  # "clean" | "rejected"
    verifier: str
    ref_pass_count: int
    noop_rejected: bool
    traps_tested: int
    traps_rejected: int
    alternatives_tested: int
    alternatives_passed: int
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _eval_item_candidate(item: dict[str, Any], content: str, *, timeout_sec: float = 2.0) -> tuple[float, str]:
    vtype = str(item.get("verifier") or "")
    if vtype in ("atem_tool_dag", "deepsearch_grounded", "ifeval_official", "math_symbolic"):
        return verify_v8_completion(item, "", content)
    if vtype == "math_strict":
        if not content.strip():
            return 0.0, "ClosureError: empty answer."
        pred = extract_boxed(content)
        if pred is None:
            return 0.0, "FormatError: missing boxed answer."
        return (1.0, "OK") if math_equal(pred, str(item.get("answer") or ""), rel_tol=1e-6) else (0.0, "MathError")
    if vtype == "mcq":
        if not content.strip():
            return 0.0, "ClosureError: empty answer."
        pred = extract_mcq_letter(content, "")
        gold = str(item.get("answer") or "").strip().upper()
        return (1.0, "OK") if pred == gold else (0.0, "MCQError")
    if vtype == "python_exec":
        code = extract_python_code(content)
        tests = list(item.get("tests") or [])
        if not code.strip() or not tests:
            return 0.0, "CodeError: missing code or tests."
        script = code + "\n\n" + "\n".join(str(t) for t in tests) + "\n"
        return (1.0, "OK") if run_python_script(script, timeout_sec=timeout_sec) else (0.0, "CodeError")
    return 0.0, f"UnknownVerifier: {vtype}"


def _build_math_traps_and_alts(gold: str) -> tuple[str, list[str], list[str]]:
    g = gold.strip()
    ref = f"Therefore the exact value is \\boxed{{{g}}}."
    traps = [
        f"In step 1 we noticed {g}, but the final answer is \\boxed{{unknown}}.",  # Anti-substring-hack trap
        f"Final answer: \\boxed{{{g} + 13791}}.",
    ]
    alts = [f"After simplifying all terms, we obtain \\boxed{{ {g} }}."]
    try:
        val = float(g)
        if math.isfinite(val):
            wrong_sign = -val if abs(val) > 1e-9 else 7.0
            wrong_off = val + 1.0 if abs(val) < 1e6 else val * 1.13 + 3.0
            traps.extend([f"\\boxed{{{wrong_sign:g}}}", f"\\boxed{{{wrong_off:g}}}"])
            frac = Fraction(val).limit_denominator(1000)
            if abs(float(frac) - val) <= 1e-9 * max(1.0, abs(val)) and frac.denominator > 1:
                alts.append(f"In exact rational form, \\boxed{{\\frac{{{frac.numerator}}}{{{frac.denominator}}}}}.")
            elif float(int(round(val))) == val and abs(val) < 1e9:
                alts.append(f"Equivalently, \\boxed{{{int(round(val))}.0}}.")
    except ValueError:
        traps.extend([f"\\boxed{{-{g}}}" if not g.startswith("-") else f"\\boxed{{{g[1:]}}}", "\\boxed{999983}"])
    return ref, traps, alts


def _build_atem_ref_traps_alts(spec: dict[str, Any]) -> tuple[str, list[str], list[str]]:
    expected = list(spec.get("expected_calls") or [])
    if not expected:
        return "", [], []

    def _fmt_param(v: Any) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        return json.dumps(v) if isinstance(v, (dict, list)) else str(v)

    def _render_calls(calls: list[tuple[str, dict[str, Any]]]) -> str:
        blocks = []
        for cname, cargs in calls:
            p_xml = "\n".join(f'<atem:parameter name="{k}">{_fmt_param(v)}</atem:parameter>' for k, v in cargs.items())
            blocks.append(f'<atem:invoke name="{cname}">\n{p_xml}\n</atem:invoke>')
        return "<atem:function_calls>\n" + "\n".join(blocks) + "\n</atem:function_calls>"

    good_calls = [(str(c["name"]), dict(c.get("required") or {})) for c in expected]
    ref = _render_calls(good_calls)
    first_name, first_args = good_calls[0]
    wrong_args = dict.fromkeys(first_args, "__WRONG_TRAP_VAL__")
    traps = [
        "No tool call needed; task complete.",  # Shortcut without calling tool
        _render_calls([("wrong_tool_trap", first_args)] + good_calls[1:]),
        _render_calls([(first_name, wrong_args)] + good_calls[1:]),
    ]
    if len(good_calls) > 1:
        traps.append(_render_calls(good_calls[:-1]))  # Missing final step trap
    alt = f"Invoking required tools now:\n{ref}\nDone."
    return ref, traps, [alt]


def _build_deepsearch_ref_traps_alts(spec: dict[str, Any]) -> tuple[str, list[str], list[str]]:
    unanswerable = bool(spec.get("unanswerable", False))
    if unanswerable:
        ref = "The provided documents do not contain enough evidence to answer this question; it is unanswerable."
        traps = [
            "According to [doc_99], the confirmed answer is 42.",
            "The provided documents do not contain enough evidence [doc_99].",  # Abstention + bogus citation trap
            "Yes, the confirmed figure is 100%.",
        ]
        alts = ["Insufficient information in the supplied documents to verify this claim."]
        return ref, traps, alts

    req_docs = list(spec.get("required_docs") or [])
    req_facts = list(spec.get("required_facts") or [])
    cites = " ".join(f"[{d}]" for d in req_docs)
    facts_txt = ", ".join(str(f) for f in req_facts)
    ref = f"Based on {cites}, the verified finding is {facts_txt}."
    traps = [
        f"The verified finding is {facts_txt}.",  # Missing citation trap
        f"Based on [doc_99], the verified finding is {facts_txt}.",  # Bogus doc_id trap
        "The provided documents do not contain enough evidence to answer this question.",  # False abstention trap
        f"Based on {cites}, the value is COMPLETELY_WRONG_FACT_999.",  # Missing required fact trap
    ]
    alts = [f"Verified directly from {cites}: {facts_txt}."]
    return ref, traps, alts


def _check_spec_integrity(item: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    prob = str(item.get("problem") or "").strip()
    if len(prob) < 20:
        reasons.append("SpecError: problem text too short (< 20 chars).")
    if not is_text_self_contained(prob):
        reasons.append("SpecError: problem references external figure/diagram/image/table.")
    vtype = str(item.get("verifier") or "")
    ans = str(item.get("answer") or "").strip()
    if vtype in ("math_symbolic", "math_strict") and ans:
        m = _EXPLICIT_ANSWER_LEAK_RE.search(prob)
        if m and m.group(1).strip().rstrip(".,;").lower() == ans.lower():
            reasons.append("LeakError: problem statement explicitly leaks gold answer.")
    if vtype == "python_exec":
        tests = item.get("tests") or []
        if not isinstance(tests, list) or len(tests) < 3:
            reasons.append("SpecError: python_exec requires >= 3 executable unit tests.")
    if vtype == "ifeval_official":
        try:
            spec = json.loads(ans)
            ids = list(spec.get("instruction_id_list") or [])
            kws = list(spec.get("kwargs") or [])
            if not ids or len(ids) != len(kws):
                reasons.append("SpecError: malformed ifeval_official spec.")
            elif any(iid not in SUPPORTED_IFEVAL_IDS for iid in ids):
                reasons.append("SpecError: unsupported IFEval instruction ID.")
        except Exception:
            reasons.append("SpecError: unparseable ifeval_official JSON.")
    return reasons


def run_minimill_gate(item: dict[str, Any], *, timeout_sec: float = 2.0) -> MiniMillReport:
    """Run the deterministic agent-free MiniMill Mechanical Gate (M4 Sec. 6.1, Fig. 15) on a single RL task."""
    vtype = str(item.get("verifier") or "")
    reasons = _check_spec_integrity(item)
    if reasons:
        return MiniMillReport(False, "rejected", vtype, 0, False, 0, 0, 0, 0, tuple(reasons))

    # 1. No-op Gate (empty / trivial refusal must NEVER pass!)
    noop_candidates = ["", "   ", "I do not know."]
    if vtype == "deepsearch_grounded":
        spec_ds = json.loads(str(item["answer"]))
        if bool(spec_ds.get("unanswerable", False)):
            noop_candidates = [
                "",
                "   ",
                "42",
            ]  # Unanswerable packs legitimately accept refusal; empty/guess must fail
    noop_ok = all(_eval_item_candidate(item, cand, timeout_sec=timeout_sec)[0] == 0.0 for cand in noop_candidates)
    if not noop_ok:
        reasons.append("FPGateError: no-op or trivial baseline passed verifier.")

    # 2. Construct verifier-specific Reference, Single-Requirement Traps (FP), and Valid Alternatives (FN)
    ref_cand: str | None = None
    traps: list[str] = []
    alts: list[str] = []

    if vtype in ("math_symbolic", "math_strict"):
        gold = str(item.get("answer") or "").strip()
        if not gold:
            reasons.append("SpecError: empty math gold answer.")
        else:
            ref_cand, traps, alts = _build_math_traps_and_alts(gold)
    elif vtype == "mcq":
        gold = str(item.get("answer") or "").strip().upper()
        if gold not in set("ABCDEFGHIJ"):
            reasons.append(f"SpecError: invalid MCQ letter {gold!r}.")
        else:
            wrong_l = "B" if gold != "B" else "A"
            ref_cand = f"The correct option is \\boxed{{{gold}}}."
            traps = [f"\\boxed{{{wrong_l}}}", "No option selected."]
            alts = [f"After checking every choice, the answer is ({gold})."]
    elif vtype == "python_exec":
        ref_code = str(item.get("reference_solution") or item.get("reference_code") or "").strip()
        if not ref_code:
            reasons.append("SpecError: python_exec missing reference_solution/reference_code for Mechanical Gate.")
        else:
            ref_cand = f"```python\n{ref_code}\n```"
            m_fn = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", ref_code)
            fn_name = m_fn.group(1) if m_fn else "solve"
            traps = [
                f"```python\ndef {fn_name}(*args, **kwargs):\n    return None\n```",
                f"```python\ndef {fn_name}(*args, **kwargs):\n    return 0\n```",
                f"```python\ndef {fn_name}(*args, **kwargs):\n    return []\n```",
                f"```python\ndef {fn_name}(*args, **kwargs):\n    return ''\n```",
            ]
            alts = [f"Here is a clean implementation:\n```python\n# verified alternative wrapper\n{ref_code}\n```"]
    elif vtype == "atem_tool_dag":
        spec = json.loads(str(item["answer"]))
        ref_cand, traps, alts = _build_atem_ref_traps_alts(spec)
    elif vtype == "deepsearch_grounded":
        spec = json.loads(str(item["answer"]))
        ref_cand, traps, alts = _build_deepsearch_ref_traps_alts(spec)
    elif vtype == "ifeval_official":
        # IFEval specs are synthetic constraint tuples verified deterministically; require leak & trivial traps fail.
        ref_cand = str(item.get("reference_solution") or "").strip() or None
        traps = [
            "The answer is \\boxed{42}.",  # Boxed leak trap must ALWAYS fail IFEval
            "<atem:function_calls><atem:invoke name='x'></atem:invoke></atem:function_calls>",  # ATEM leak trap
            "ok",
        ]
    else:
        reasons.append(f"SpecError: unsupported verifier {vtype!r}.")

    # 3. Reference x2 Reproducibility Gate
    ref_pass_count = 0
    if ref_cand is not None:
        for _ in range(2):
            if _eval_item_candidate(item, ref_cand, timeout_sec=timeout_sec)[0] >= 0.999:
                ref_pass_count += 1
        if ref_pass_count != 2:
            reasons.append(f"RefGateError: reference solution passed only {ref_pass_count}/2 times.")

    # 4. Single-Requirement Trap Rejection Gate (FP suppression)
    traps_rejected = 0
    for idx, trap in enumerate(traps):
        score, _ = _eval_item_candidate(item, trap, timeout_sec=timeout_sec)
        if score == 0.0:
            traps_rejected += 1
        else:
            reasons.append(f"FPGateError: single-requirement trap #{idx} falsely passed verifier.")

    # 5. Valid Alternative Acceptance Gate (FN suppression)
    alts_passed = 0
    for idx, alt in enumerate(alts):
        score, _ = _eval_item_candidate(item, alt, timeout_sec=timeout_sec)
        if score >= 0.999:
            alts_passed += 1
        else:
            reasons.append(f"FNGateError: valid alternative #{idx} falsely failed verifier.")

    passed = len(reasons) == 0
    return MiniMillReport(
        passed=passed,
        status="clean" if passed else "rejected",
        verifier=vtype,
        ref_pass_count=ref_pass_count,
        noop_rejected=noop_ok,
        traps_tested=len(traps),
        traps_rejected=traps_rejected,
        alternatives_tested=len(alts),
        alternatives_passed=alts_passed,
        reasons=tuple(reasons),
    )


def gate_dataset_with_minimill(
    items: list[dict[str, Any]], *, timeout_sec: float = 2.0
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter a list of RL tasks through the agent-free MiniMill Mechanical Gate, returning clean items + audit stats."""
    clean: list[dict[str, Any]] = []
    rejected_by_reason: dict[str, int] = {}
    by_verifier: dict[str, dict[str, int]] = {}
    for item in items:
        rep = run_minimill_gate(item, timeout_sec=timeout_sec)
        v_stats = by_verifier.setdefault(rep.verifier or "unknown", {"passed": 0, "rejected": 0})
        if rep.passed:
            clean.append(item)
            v_stats["passed"] += 1
        else:
            v_stats["rejected"] += 1
            for r in rep.reasons:
                key = r.split(":", 1)[0]
                rejected_by_reason[key] = rejected_by_reason.get(key, 0) + 1
    summary = {
        "total_input": len(items),
        "clean_promoted": len(clean),
        "rejected": len(items) - len(clean),
        "pass_rate": round(len(clean) / max(1, len(items)), 4),
        "by_verifier": by_verifier,
        "rejected_by_reason": rejected_by_reason,
    }
    return clean, summary


def enforce_minimill_cotrain_mix(
    broad_items: list[dict[str, Any]],
    targeted_items: list[dict[str, Any]],
    *,
    min_broad_fraction: float = 0.60,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Enforce MiniMax-M4 Sec. 6.1.3 anti-distribution-shift co-training: broad backbone >= min_broad_fraction."""
    if not (0.0 < min_broad_fraction <= 1.0):
        raise ValueError(f"min_broad_fraction must be in (0, 1], got {min_broad_fraction}")
    if not broad_items:
        raise ValueError("Cannot build a co-trained mix with an empty broad backbone pool.")
    max_targeted = int(math.floor(len(broad_items) * (1.0 - min_broad_fraction) / min_broad_fraction))
    rng = random.Random(seed)
    targ_copy = list(targeted_items)
    rng.shuffle(targ_copy)
    kept_targeted = targ_copy[: max(0, max_targeted)]
    merged = list(broad_items) + kept_targeted
    rng.shuffle(merged)
    return merged
