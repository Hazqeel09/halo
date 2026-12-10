#!/usr/bin/env python
"""Standalone multi-benchmark evaluator and paired statistical certifier for meta-models/Muse-Glimmer-30B adapters
(MATH-500 Pass@1/Pass@k + fork entropy, AIME 2024, HumanEval live execution, and MMLU-Pro non-math retention)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import secrets
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None  # type: ignore[assignment]

try:
    from peft import PeftModel
except ImportError:
    PeftModel = None  # type: ignore[assignment]

try:
    from transformers import AutoModelForImageTextToText, AutoTokenizer
except ImportError:
    AutoModelForImageTextToText = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]

try:
    import sympy as sp
except ImportError:
    sp = None

DEFAULT_MODEL_ID = "meta-models/Muse-Glimmer-30B"
DEFAULT_MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"
DEFAULT_TEMPLATE = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"


def extract_boxed(text: str) -> str | None:
    """Extract the last balanced ``\\boxed{...}`` expression, with fallbacks for ``####`` and final-answer phrases."""
    idx = text.rfind("\\boxed{")
    if idx != -1:
        start = idx + len("\\boxed{")
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            return text[start : i - 1].strip()
    m = re.findall(r"####\s*([^\n]+)", text)
    if m:
        return m[-1].strip()
    m2 = re.findall(r"(?:final answer(?:\s+is)?|answer is)[:\s]*\$?([^\n$]+)", text, flags=re.IGNORECASE)
    if m2:
        return m2[-1].strip().rstrip(".")
    return None


def _clean_math(text: str | None) -> str:
    if not text:
        return ""
    s = text.strip().strip("$").strip()
    # Strip escaped dollar currency signs (e.g. \$50 -> 50) without touching math syntax.
    s = s.replace("\\$", "")
    # Strip thousands-grouping {, } ONLY before exact 3-digit groups (so 1{,}000 -> 1000, while 1{,}2 stays 1,2!).
    s = re.sub(r"(?<=\d)\{,\}(?=\d{3}(?!\d))", "", s)
    s = s.replace("{,}", ",")
    # Strip classic TeX {\rm ...}, {\bf ...} and nested LaTeX text/font wrappers cleanly.
    for _ in range(4):
        prev = s
        s = re.sub(r"\{\\(?:rm|bf|it|sf|tt)\s+([^{}]*)\}", r"\1", s)
        for pat in (
            r"\\left",
            r"\\right",
            r"\\,",
            r"\\;",
            r"\\!",
            r"\\:",
            r"(?<!\\)\\ ",  # Escaped space only — NEVER eat the second backslash of a matrix row break `\\ `!
            r"\\quad",
            r"\\qquad",
            r"\\text\{([^{}]*)\}",
            r"\\mathrm\{([^{}]*)\}",
            r"\\mathbf\{([^{}]*)\}",
            r"\\textbf\{([^{}]*)\}",
            r"\\textrm\{([^{}]*)\}",
            r"\\textit\{([^{}]*)\}",
            r"\\operatorname\{([^{}]*)\}",
            r"\\mbox\{([^{}]*)\}",
            r"\\rm\s+",
        ):
            s = re.sub(pat, r"\1" if "([^{}]*)" in pat else "", s)
        if s == prev:
            break
    # Normalize brace-less LaTeX commands (\dfrac/\tfrac -> \frac, \frac 59 / \frac9{19} / \dfrac1x, 5\sqrt5).
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\frac\s+(\d)\s+(\d)(?!\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s+(\d)(\d)(?!\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*\{([^{}]+)\}", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*\{([^{}]+)\}\s*([0-9a-zA-Z])(?![0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])([0-9a-zA-Z])(?![0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s+([0-9a-zA-Z])(?![0-9a-zA-Z])", r"\\sqrt{\1}", s)
    s = re.sub(r"\\sqrt([0-9a-zA-Z])(?![0-9a-zA-Z])", r"\\sqrt{\1}", s)
    # Normalize degree notation (90^{\circ}, 90^\circ, 90°) and single-token braced subscripts (52_{8} -> 52_8).
    s = re.sub(r"\^\{?\\circ\}?", "°", s)
    s = re.sub(r"_\{([0-9A-Za-z]+)\}", r"_\1", s)
    return s.replace(" ", "").rstrip(".")


_INT_LITERAL_RE = re.compile(r"^[+-]?\d+$")
_VAR_LHS_RE = re.compile(r"^(?:\\[a-zA-Z]+|[a-zA-Z])(?:_\{?[0-9a-zA-Z\\]+\}?)?(?:/[a-zA-Z0-9_\\]+)?$")
_INEQ_RE = re.compile(r"(?:\\le|\\ge|\\leq|\\geq|\\ne|<|>)")
_DECIMAL_PLACES_RE = re.compile(r"^[+-]?\d+\.(\d+)$")
_PROSE_UNITS = (
    "inches|inch|feet|foot|ft|miles|mile|yards|yard|meters|meter|metres|metre|seconds|second|hours|hour|"
    "minutes|minute|days|day|years|year|degrees|degree|dollars|dollar|cents|cent|units|unit|squareunits|"
    "cubicinches|squareinches|percent|pct"
)
_MULTI_CHAR_SI_UNITS = (
    "kg|mg|cm|mm|km|um|nm|ms|us|ns|min|hr|yr|kN|MN|kJ|MJ|eV|keV|MeV|GeV|TeV|kW|MW|mW|Pa|kPa|MPa|GPa|atm|bar|"
    "Hz|kHz|MHz|GHz|mV|kV|mA|uA|mC|uC|uF|nF|pF|mH|uH|mT|uT|mol|mmol|rad|sr|deg|Ohm|ohm|mL|ly|pc|AU|amu|Da|"
    f"cal|kcal|erg|dyn|Wb|lm|lx|Bq|Gy|Sv|{_PROSE_UNITS}"
)
_SINGLE_CHAR_SI_UNITS = "m|s|g|N|J|W|V|A|C|F|H|T|K|L|h"
_ANY_SI_UNIT = f"(?:{_MULTI_CHAR_SI_UNITS}|{_SINGLE_CHAR_SI_UNITS})"
_UNIT_EXP = r"(?:\^\{?[+-]?\d\}?)?"
_COMPOUND_OR_MULTI_UNIT_RE = re.compile(
    rf"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?:\^?\\circ|°|%|"
    rf"(?:{_MULTI_CHAR_SI_UNITS}){_UNIT_EXP}(?:/{_ANY_SI_UNIT}{_UNIT_EXP})?|"
    rf"(?:{_SINGLE_CHAR_SI_UNITS}){_UNIT_EXP}/{_ANY_SI_UNIT}{_UNIT_EXP})"
)
_EXPLICIT_SEP_UNIT_RE = re.compile(
    rf"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?:{_ANY_SI_UNIT}{_UNIT_EXP}(?:/{_ANY_SI_UNIT}{_UNIT_EXP})?)"
)
_RAW_UNIT_SEP_RE = re.compile(r"\d(?:\^\{?[+-]?\d+\}?)?(?:\s|\\,|\\;|\\:|\\!|\\text\{|\\mathrm\{|\\mbox\{)+[a-zA-Z]")


def _parse_numeric_value(
    s: str, *, allow_trailing_units: bool = False, has_explicit_unit_sep: bool = False
) -> float | None:
    """Parse a clean numeric or LaTeX scientific-notation string (e.g. ``4.86\\cdot10^{4}``) into float64."""
    # Only strip thousands commas before exact 3-digit groups so "1,2" is NEVER parsed as 12!
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s.replace("\\%", "").rstrip("%").strip())
    if not t:
        return None
    # Normalize LaTeX scientific notation: 4.86\cdot10^{4} or 4.86\times10^{-3} -> 4.86e4 / 4.86e-3
    t = re.sub(
        r"([+-]?\d+(?:\.\d+)?)\s*(?:\\cdot|\\times|\*)\s*10\^\{?([+-]?\d+)\}?",
        r"\1e\2",
        t,
    )
    t = re.sub(r"^10\^\{?([+-]?\d+)\}?$", r"1e\1", t)
    try:
        val = float(t)
        return val if math.isfinite(val) else None
    except ValueError:
        pass
    if allow_trailing_units:
        # Match ONLY validated SI/physics/prose units (never math variables like x, i, e, n, pi!). Single-letter SI
        # units (m, s, g, ...) require an explicit separator (space, \,, \text{}, \mathrm{}, \mbox{}) in the raw text.
        m = _COMPOUND_OR_MULTI_UNIT_RE.fullmatch(t)
        if m is None and has_explicit_unit_sep:
            m = _EXPLICIT_SEP_UNIT_RE.fullmatch(t)
        if m:
            try:
                val = float(m.group(1))
                return val if math.isfinite(val) else None
            except ValueError:
                return None
    return None


def _strip_validated_prefix(expr: str, other: str) -> str:
    """Strip sound symbolic/inequality wrappers (``x = val``, ``x \\in {set}``, ``3<x<=4 i.e. (3,4]``, consistent
    chained ``\\approx``) WITHOUT allowing adversarial hacks like ``0 i.e. 42``, ``y \\in 42``, or ``x = 0 = 42``."""
    out = expr
    # 1. Valid trailing reformulation ONLY when prefix is an inequality/relation (NEVER bare number like "0 i.e. 42").
    if "i.e." not in other.lower() and re.search(r"i\.e\.", out, flags=re.IGNORECASE):
        ie_parts = re.split(r"i\.e\.", out, maxsplit=1, flags=re.IGNORECASE)
        if len(ie_parts) == 2 and _INEQ_RE.search(ie_parts[0]):
            tail = re.sub(
                r"^(?:therangeis|theintervalis|thesolutionis|so|hence|thus)", "", ie_parts[1], flags=re.IGNORECASE
            )
            if tail:
                out = tail
    # 2. Set/interval membership ONLY when LHS is a valid variable AND RHS is a set/interval (NEVER "y \in 42").
    if "\\in" not in other and "\\in" in out:
        in_parts = out.split("\\in")
        if len(in_parts) == 2 and _VAR_LHS_RE.fullmatch(in_parts[0]) and in_parts[1]:
            rhs = in_parts[1]
            if rhs.startswith(("\\{", "(", "[")):
                if (
                    rhs.startswith("\\{")
                    and rhs.endswith("\\}")
                    and not (other.startswith("\\{") and other.endswith("\\}"))
                ):
                    rhs = rhs[2:-2]
                out = rhs
    # 3. Single equation assignment (e.g. "m_{\max}=n^2-n-1" or "T\approx 4.86e4") OR consistent chained \approx.
    rel_pat = r"(?:\\approx|\\simeq|\\sim|=)"
    if not re.search(rel_pat, other) and re.search(rel_pat, out):
        parts = re.split(rel_pat, out)
        if len(parts) == 2 and parts[1]:
            lhs = parts[0]
            if not lhs or _VAR_LHS_RE.fullmatch(lhs):
                out = parts[1]
        elif len(parts) >= 3 and parts[-1] and all("," not in p and ";" not in p for p in parts[:-1]):
            # Allow chained approximations ONLY when "=" is NOT chaining inconsistent values and every intermediate
            # numeric value agrees with the final value within 2% (e.g. "x\approx 1.30 m\approx 1.3", NOT "x=0=42"!).
            if "=" not in out:
                lhs_ok = (not parts[0]) or bool(_VAR_LHS_RE.fullmatch(parts[0]))
                f_last = _parse_numeric_value(parts[-1], allow_trailing_units=True, has_explicit_unit_sep=True)
                if lhs_ok and f_last is not None:
                    consistent = True
                    for mid in parts[1:-1]:
                        f_mid = _parse_numeric_value(mid, allow_trailing_units=True, has_explicit_unit_sep=True)
                        if f_mid is None or (
                            abs(f_mid - f_last) > 0.02 * max(abs(f_last), 1e-12)
                            and not (f_last == 0.0 and f_mid == 0.0)
                        ):
                            consistent = False
                            break
                    if consistent:
                        out = parts[-1]
    return out


def _has_unit_sep(raw: str | None) -> bool:
    return bool(
        raw
        and (
            _RAW_UNIT_SEP_RE.search(raw) or re.search(r"\d(?:\^\{?[+-]?\d+\}?)?(?:\s|\\,|\\;)*\{\\rm\s+[a-zA-Z]", raw)
        )
    )


def math_equal(
    pred: str | None,
    gold: str | None,
    *,
    rel_tol: float = 1e-6,
    allow_decimal_rounding: bool = False,
) -> bool:
    """Deterministic exact, numeric, and symbolic (SymPy) equivalence check for math and physics answers.

    Enforces exact integer equality (``1000000 != 1000001``), exact zero matching (``0 != 1e-9``), strictly relative
    tolerance for non-zero floats (no ``max(1.0, |g|)`` loophole on small physical constants), and symmetric LaTeX
    normalization across both ``pred`` and ``gold``.
    """
    cp_raw, cg_raw = _clean_math(pred), _clean_math(gold)
    if not cp_raw or not cg_raw:
        return False
    cp = _strip_validated_prefix(cp_raw, cg_raw)
    cg = _strip_validated_prefix(cg_raw, cp)
    if cp == cg:
        return True
    # Symmetric degree stripping when one side carries ° and the other is bare numeric/symbolic (90 vs 90^\circ).
    if cp.endswith("°") != cg.endswith("°") and cp.rstrip("°") == cg.rstrip("°"):
        return True
    # Pure integer exactness: two integer literals MUST match identically (never accept 1000000 == 1000001!).
    cp_no_commas = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", cp)
    cg_no_commas = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", cg)
    if _INT_LITERAL_RE.fullmatch(cp_no_commas) and _INT_LITERAL_RE.fullmatch(cg_no_commas):
        return int(cp_no_commas) == int(cg_no_commas)

    fg = _parse_numeric_value(cg, allow_trailing_units=True, has_explicit_unit_sep=_has_unit_sep(gold))
    if fg is not None:
        fp = _parse_numeric_value(cp, allow_trailing_units=True, has_explicit_unit_sep=_has_unit_sep(pred))
        if fp is not None:
            if fg == 0.0:
                return fp == 0.0
            tol = rel_tol * abs(fg)
            if allow_decimal_rounding:
                m_dec = _DECIMAL_PLACES_RE.fullmatch(cg_no_commas)
                if m_dec:
                    tol = max(tol, 0.55 * (10.0 ** (-len(m_dec.group(1)))))
            if abs(fp - fg) <= tol:
                return True
    if sp is not None:
        try:

            def _to_expr(expr: str):
                e2 = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", expr.rstrip("°"))
                # Expand nested LaTeX constructs bottom-up (sqrt, braced powers, nested frac) before SymPy parsing.
                for _ in range(6):
                    prev = e2
                    e2 = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", e2)
                    e2 = re.sub(r"\^\{([^{}]+)\}", r"**(\1)", e2)
                    e2 = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", e2)
                    if e2 == prev:
                        break
                e2 = e2.replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "pi").replace("^", "**")
                # Insert implicit multiplication (e.g. 2pi -> 2*pi, 3sqrt(2) -> 3*sqrt(2), 2(x+1) -> 2*(x+1))
                # without corrupting scientific notation like 1e-5 or 4.86e4.
                e2 = re.sub(r"(\d)(?![eE][+-]?\d)([a-zA-Z(])", r"\1*\2", e2)
                e2 = re.sub(r"(\))(\d|[a-zA-Z(])", r"\1*\2", e2)
                return sp.sympify(e2)

            ep, eg = _to_expr(cp), _to_expr(cg)
            diff_expr = sp.simplify(ep - eg)
            if diff_expr == 0:
                return True
            if rel_tol > 1e-6 or allow_decimal_rounding:
                val_p = complex(sp.N(ep))
                val_g = complex(sp.N(eg))
                if abs(val_p.imag) < 1e-9 and abs(val_g.imag) < 1e-9:
                    if val_g.real == 0.0:
                        return val_p.real == 0.0
                    tol = rel_tol * abs(val_g.real)
                    if allow_decimal_rounding:
                        m_dec = _DECIMAL_PLACES_RE.fullmatch(cg_no_commas)
                        if m_dec:
                            tol = max(tol, 0.55 * (10.0 ** (-len(m_dec.group(1)))))
                    if abs(val_p.real - val_g.real) <= tol:
                        return True
        except Exception:
            pass
    return False


def is_closed(content: str, finish_reason: str | None) -> bool:
    """Single canonical completion-closure predicate shared across ALL evaluators.

    Requires BOTH non-empty user-facing output AND natural stop termination (``finish_reason == 'stop'``), preventing
    mid-``to=user`` token-cap truncations from being miscounted as closed completions.
    """
    return bool((content or "").strip()) and finish_reason == "stop"


def sort_indices_by_length(prompts: Sequence[str]) -> tuple[list[int], list[int]]:
    """Deterministic prompt-length permutation ``(order, inv_order)`` for stable batch-layout vLLM generation."""
    order = sorted(range(len(prompts)), key=lambda i: (len(prompts[i]), i))
    inv = [0] * len(order)
    for pos, orig in enumerate(order):
        inv[orig] = pos
    return order, inv


def parse_muse_generation(raw_with_special: str) -> tuple[str, str]:
    """Parse Muse-Glimmer ``to=self`` / ``to=user`` channels into ``(reasoning_content, content)``."""
    reasoning = ""
    content = ""
    m_self = re.search(
        r"(?:<\|start\|>assistant)?\s*to=self<\|message\|>(.*?)(?:<\|eom\|>|<\|eot\|>|$)",
        raw_with_special,
        flags=re.DOTALL,
    )
    if m_self:
        reasoning = m_self.group(1).strip()
    m_user = re.search(
        r"(?:<\|start\|>assistant)?\s*to=user<\|message\|>(.*?)(?:<\|eot\|>|<\|eom\|>|$)",
        raw_with_special,
        flags=re.DOTALL,
    )
    if m_user:
        content = m_user.group(1).strip()
    if not content and not reasoning:
        content = re.sub(r"<\|[^|]+\|>", "", raw_with_special).strip()
    return reasoning, content


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return blocks[-1].strip() if blocks else text.strip()


def run_python_script(script: str, timeout_sec: float = 3.0) -> bool:
    """Tamper-resistant Python execution runner using an isolated temp-file harness + cryptographic pass sentinel.

    Calling ``sys.exit(0)``, ``os._exit(0)``, or ``quit()`` exits before the harness prints the unique random sentinel
    and therefore strictly FAILS verification.
    """
    sentinel = f"__HALO_PASS_{secrets.token_hex(16)}__"
    try:
        with tempfile.TemporaryDirectory() as td:
            user_file = Path(td) / "solution_and_tests.py"
            harness_file = Path(td) / "harness.py"
            user_file.write_text(script, encoding="utf-8")
            harness_file.write_text(
                "import runpy, sys\n"
                f"runpy.run_path({str(user_file)!r}, run_name='__main__')\n"
                f"sys.stdout.write('\\n' + {sentinel!r} + '\\n')\n"
                "sys.stdout.flush()\n",
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, "-I", str(harness_file)],
                cwd=td,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            return res.returncode == 0 and sentinel in res.stdout.splitlines()
    except Exception:
        return False


def _strip_latex_wrappers(text: str) -> str:
    """Unwrap nested LaTeX font/text macros and strip command names so MCQ/IFEval parsers never match macro letters."""
    cur = text
    for _ in range(4):
        prev = cur
        cur = re.sub(r"\{\\(?:rm|bf|it|sf|tt)\s+([^{}]*)\}", r"\1", cur)
        cur = re.sub(
            r"\\(?:text|mathrm|mathbf|textbf|textrm|textit|operatorname|mbox)\s*\{([^{}]*)\}",
            r"\1",
            cur,
        )
        if cur == prev:
            break
    return re.sub(r"\\[a-zA-Z]+", " ", cur)


def extract_mcq_letter(content: str, reasoning: str) -> str | None:
    boxed = extract_boxed(content) or extract_boxed(reasoning)
    if boxed:
        cleaned = _strip_latex_wrappers(boxed).strip()
        m_exact = re.fullmatch(r"[\s\(\)\[\].:$]*([A-J])[\s\(\)\[\].:$]*", cleaned.upper())
        if m_exact:
            return m_exact.group(1)
        m_kw = re.findall(r"(?:answer is|option|choice)\s*\(?([A-J])\)?", cleaned, flags=re.IGNORECASE)
        if m_kw:
            return m_kw[-1].upper()
        m_upper = re.search(r"\b([A-J])\b", cleaned)
        if m_upper:
            return m_upper.group(1)
        # Allow compact option tags like "B2" or "(C)" while NEVER grabbing letters inside prose ("None of the above")!
        m_tag = re.fullmatch(r"[\s\(\)\[\].:$]*([A-J])\d+[\s\(\)\[\].:$]*", cleaned)
        if m_tag:
            return m_tag.group(1)
        return None
    m3 = re.findall(r"(?:answer is|option|choice)\s*\(?([A-J])\)?", content, flags=re.IGNORECASE)
    return m3[-1].upper() if m3 else None


def distinct_n(token_lists: list[list[int]], n: int = 4) -> float:
    total = 0
    uniq: set[tuple[int, ...]] = set()
    for seq in token_lists:
        if len(seq) < n:
            continue
        for i in range(len(seq) - n + 1):
            uniq.add(tuple(seq[i : i + n]))
            total += 1
    return float(len(uniq) / total) if total > 0 else 0.0


def select_mmlu_nonstem(rows: list[dict[str, Any]], limit: int = 128) -> list[dict[str, Any]]:
    """Deterministic round-robin stratified sample across all non-STEM MMLU-Pro categories."""
    excluded = {"math", "physics", "biology", "chemistry", "computer science"}
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        cat = str(row.get("category", "")).strip().lower()
        if cat not in excluded:
            by_cat.setdefault(cat, []).append(row)
    cats = sorted(by_cat)
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < limit and cats:
        progressed = False
        for cat in cats:
            bucket = by_cat[cat]
            if idx < len(bucket):
                selected.append(bucket[idx])
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
        idx += 1
    return selected


SUPPORTED_IFEVAL_IDS = frozenset(
    {
        "punctuation:no_comma",
        "length_constraints:number_words",
        "length_constraints:number_sentences",
        "length_constraints:number_paragraphs",
        "length_constraints:nth_paragraph_first_word",
        "keywords:existence",
        "keywords:forbidden_words",
        "keywords:frequency",
        "keywords:letter_frequency",
        "detectable_format:json_format",
        "detectable_format:number_bullet_lists",
        "detectable_format:number_highlighted_sections",
        "detectable_format:title",
        "detectable_format:multiple_sections",
        "detectable_format:constrained_response",
        "detectable_content:number_placeholders",
        "detectable_content:postscript",
        "change_case:english_capital",
        "change_case:english_lowercase",
        "change_case:capital_word_frequency",
        "startend:end_checker",
        "startend:quotation",
        "combination:repeat_prompt",
        "combination:two_responses",
        "language:response_language",
    }
)

_CONSTRAINED_RESPONSES = frozenset({"my answer is yes.", "my answer is no.", "my answer is maybe."})

# Deterministic zero-dependency Unicode script & Latin function-word language detector covering all Google IFEval codes.
_SCRIPT_LANG_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "zh": ((0x4E00, 0x9FFF), (0x3400, 0x4DBF)),
    "ja": ((0x3040, 0x30FF),),
    "ko": ((0xAC00, 0xD7AF), (0x1100, 0x11FF)),
    "ar": ((0x0600, 0x06FF),),
    "fa": ((0x0600, 0x06FF),),
    "ur": ((0x0600, 0x06FF),),
    "hi": ((0x0900, 0x097F),),
    "mr": ((0x0900, 0x097F),),
    "ne": ((0x0900, 0x097F),),
    "bn": ((0x0980, 0x09FF),),
    "pa": ((0x0A00, 0x0A7F),),
    "gu": ((0x0A80, 0x0AFF),),
    "ta": ((0x0B80, 0x0BFF),),
    "te": ((0x0C00, 0x0C7F),),
    "kn": ((0x0C80, 0x0CFF),),
    "th": ((0x0E00, 0x0E7F),),
    "el": ((0x0370, 0x03FF),),
    "he": ((0x0590, 0x05FF),),
    "ru": ((0x0400, 0x04FF),),
    "uk": ((0x0400, 0x04FF),),
    "bg": ((0x0400, 0x04FF),),
}
_LATIN_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset({"the", "and", "that", "with", "for", "this", "from", "have", "are", "was", "were", "not", "you"}),
    "es": frozenset(
        {"el", "la", "los", "las", "que", "para", "con", "una", "por", "como", "pero", "más", "está", "son"}
    ),
    "fr": frozenset(
        {"le", "la", "les", "des", "que", "dans", "pour", "avec", "une", "est", "sont", "pas", "plus", "sur"}
    ),
    "de": frozenset(
        {"der", "die", "das", "und", "ist", "nicht", "mit", "für", "eine", "ein", "auf", "auch", "als", "sind"}
    ),
    "it": frozenset(
        {"il", "lo", "la", "gli", "che", "per", "con", "una", "sono", "non", "più", "come", "anche", "della"}
    ),
    "pt": frozenset(
        {"os", "as", "que", "para", "com", "uma", "por", "não", "mais", "como", "está", "são", "dos", "das"}
    ),
    "nl": frozenset(
        {"de", "het", "een", "van", "en", "dat", "met", "voor", "zijn", "niet", "ook", "maar", "op", "aan"}
    ),
    "pl": frozenset(
        {"nie", "się", "jest", "jak", "ale", "dla", "przez", "tego", "oraz", "tylko", "może", "bardzo", "które"}
    ),
    "tr": frozenset(
        {"bir", "ve", "bu", "için", "ile", "olarak", "daha", "çok", "olan", "gibi", "kadar", "ancak", "değil"}
    ),
    "vi": frozenset(
        {"của", "và", "các", "trong", "cho", "không", "được", "một", "với", "những", "người", "này", "khi"}
    ),
    "id": frozenset(
        {"yang", "dan", "dari", "untuk", "dengan", "pada", "tidak", "dalam", "adalah", "ini", "itu", "juga"}
    ),
    "sw": frozenset({"na", "ya", "wa", "kwa", "katika", "ni", "kama", "lakini", "pia", "hii", "hiyo", "sana", "watu"}),
    "sv": frozenset({"och", "att", "det", "som", "för", "med", "inte", "till", "den", "har", "är", "ett", "kan"}),
    "fi": frozenset(
        {"ja", "on", "että", "oli", "kun", "mutta", "myös", "vain", "kuin", "ovat", "hän", "tämä", "sekä"}
    ),
    "da": frozenset({"og", "det", "som", "for", "med", "ikke", "til", "den", "har", "er", "fra", "kan", "men"}),
    "no": frozenset({"og", "det", "som", "for", "med", "ikke", "til", "den", "har", "er", "fra", "kan", "men"}),
    "cs": frozenset({"že", "pro", "jsou", "jako", "ale", "byl", "není", "které", "nebo", "tento", "velmi", "také"}),
    "ro": frozenset({"și", "care", "pentru", "este", "sunt", "sau", "dar", "mai", "fost", "într", "acest", "când"}),
    "hu": frozenset({"és", "hogy", "nem", "egy", "vagy", "mint", "még", "csak", "volt", "van", "mert", "ezt"}),
    "ca": frozenset({"els", "les", "que", "per", "amb", "una", "com", "més", "està", "són", "dels", "també"}),
    "hr": frozenset({"je", "su", "za", "kao", "ali", "nije", "koji", "ili", "ovaj", "vrlo", "tako", "što"}),
    "sk": frozenset({"že", "pre", "sú", "ako", "ale", "bol", "nie", "ktoré", "alebo", "tento", "veľmi", "tiež"}),
    "lv": frozenset({"un", "ir", "ka", "par", "bet", "arī", "vai", "kas", "nav", "tikai", "ļoti", "kā"}),
    "lt": frozenset({"ir", "kad", "yra", "bet", "taip", "arba", "kurie", "nėra", "tik", "labai", "kaip", "su"}),
}


def _detect_response_language(text: str, target_lang: str) -> bool:
    """Zero-dependency deterministic ISO-639-1 language check for Google IFEval ``language:response_language``."""
    lang = target_lang.strip().lower().split("-")[0]
    if not text.strip() or not lang:
        return False
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    if lang in _SCRIPT_LANG_RANGES:
        ranges = _SCRIPT_LANG_RANGES[lang]
        hits = sum(1 for ch in letters if any(lo <= ord(ch) <= hi for lo, hi in ranges))
        if lang == "ja":
            cjk_hits = sum(1 for ch in letters if (0x3040 <= ord(ch) <= 0x30FF) or (0x4E00 <= ord(ch) <= 0x9FFF))
            return hits >= 1 and (cjk_hits / len(letters)) >= 0.5
        if lang == "zh":
            kana = sum(1 for ch in letters if 0x3040 <= ord(ch) <= 0x30FF)
            return kana == 0 and (hits / len(letters)) >= 0.5
        if lang in ("uk", "ru", "bg") and (hits / len(letters)) >= 0.5:
            low = text.lower()
            if lang == "uk":
                return any(ch in low for ch in ("є", "ї", "і", "ґ")) or "що" in low or "це" in low
            if lang == "ru":
                return not any(ch in low for ch in ("є", "ї", "ґ"))
            return True
        if lang in ("fa", "ur", "ar") and (hits / len(letters)) >= 0.5:
            if lang == "fa":
                return any(ch in text for ch in ("پ", "چ", "ژ", "گ", "ی")) or "است" in text
            if lang == "ur":
                return any(ch in text for ch in ("ٹ", "ڈ", "ڑ", "ے", "ں")) or "ہے" in text
            return True
        return (hits / len(letters)) >= 0.5

    latin = sum(1 for ch in letters if ord(ch) < 0x0250 or (0x1E00 <= ord(ch) <= 0x1EFF))
    if latin / len(letters) < 0.6:
        return False
    words = re.findall(r"[^\W\d_]+", text.lower())
    if not words:
        return False
    if lang not in _LATIN_STOPWORDS:
        return True
    scores = {code: sum(1 for w in words if w in sw) for code, sw in _LATIN_STOPWORDS.items()}
    best_score = max(scores.values())
    if best_score == 0:
        return False
    target_score = scores[lang]
    if lang in ("da", "no"):
        return max(scores["da"], scores["no"]) == best_score and target_score > 0
    return target_score == best_score and target_score >= 1


def _check_relation(count: int, target: int, relation: str | None) -> bool:
    rel = (relation or "at least").strip().lower()
    if rel == "less than":
        return count < target
    if rel in ("at most", "less than or equal to"):
        return count <= target
    if rel in ("exact", "equal to"):
        return count == target
    return count >= target


_SENTENCE_ABBREV_RE = re.compile(
    r"\b(?:dr|mr|mrs|ms|prof|sr|jr|st|mt|vs|etc|fig|no|vol|rev|gen|col|lt|sgt|capt|inc|ltd|corp|co|"
    r"jan|feb|mar|apr|aug|sep|sept|oct|nov|dec)\.(?=\s)",
    flags=re.IGNORECASE,
)
_SENTENCE_DOTTED_ABBREV_RE = re.compile(
    r"\b(?:e\.g|i\.e|ph\.d|m\.d|b\.a|m\.s|a\.m|p\.m|u\.s\.a|u\.s|u\.k)\.",
    flags=re.IGNORECASE,
)


def _count_sentences(text: str) -> int:
    """Abbreviation- and numbered-list-safe pure-Python sentence counter aligned with Google IFEval Punkt splitting."""
    if not text.strip():
        return 0
    s = _SENTENCE_DOTTED_ABBREV_RE.sub(lambda m: m.group(0).replace(".", "\u0000"), text)
    s = _SENTENCE_ABBREV_RE.sub(lambda m: m.group(0)[:-1] + "\u0000", s)
    # Protect line-leading numbered list indices ("1. Item") so they don't count as separate sentences.
    s = re.sub(r"(?m)(^\s*\d+)\.(?=\s+\S)", lambda m: m.group(1) + "\u0000", s)
    # Protect mid-sentence ellipsis followed by lowercase continuation ("wait... really?").
    s = re.sub(r"\.\.\.(?=\s+[a-z])", "\u0000\u0000\u0000", s)
    parts = [p.strip() for p in re.split(r"[.!?]+(?:[\"')\]]*)(?:\s+|$)", s) if re.search(r"\w", p)]
    return len(parts)


def verify_ifeval_instruction(response: str, instruction_id: str, kw: dict[str, Any]) -> bool:
    """Exact pure-Python verifier for ALL 25 official Google IFEval programmatic constraints."""
    text = response.strip()
    if not text:
        return False
    if instruction_id == "punctuation:no_comma":
        return "," not in text
    if instruction_id == "length_constraints:number_words":
        words = re.findall(r"\b\w+\b", text)
        return _check_relation(len(words), int(kw.get("num_words") or 0), kw.get("relation"))
    if instruction_id == "length_constraints:number_sentences":
        return _check_relation(_count_sentences(text), int(kw.get("num_sentences") or 0), kw.get("relation"))
    if instruction_id == "length_constraints:number_paragraphs":
        raw_paras = re.split(r"\s*\*\*\*\s*", text)
        if not raw_paras or any(not p.strip() for p in raw_paras):
            return False
        return len(raw_paras) == int(kw.get("num_paragraphs") or 1)
    if instruction_id == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
        num_p = int(kw.get("num_paragraphs") or 0)
        nth = int(kw.get("nth_paragraph") or 0)
        first_word = str(kw.get("first_word") or "").strip().lower()
        if num_p <= 0 or nth <= 0 or nth > num_p or not first_word or len(paras) != num_p:
            return False
        m = re.match(r"^[^\w]*(\w+)", paras[nth - 1])
        return bool(m and m.group(1).lower() == first_word)
    if instruction_id == "keywords:existence":
        kws = [str(w).strip().lower() for w in (kw.get("keywords") or []) if str(w).strip()]
        if not kws:
            return False
        low = text.lower()
        return all(bool(re.search(rf"\b{re.escape(w)}\b", low)) for w in kws)
    if instruction_id == "keywords:forbidden_words":
        low = text.lower()
        return all(not re.search(rf"\b{re.escape(str(w).lower())}\b", low) for w in (kw.get("forbidden_words") or []))
    if instruction_id == "keywords:frequency":
        word = str(kw.get("keyword") or "").lower()
        cnt = len(re.findall(rf"\b{re.escape(word)}\b", text.lower())) if word else 0
        return _check_relation(cnt, int(kw.get("frequency") or 0), kw.get("relation"))
    if instruction_id == "keywords:letter_frequency":
        ch = str(kw.get("letter") or "").lower()
        cnt = text.lower().count(ch) if ch else 0
        return _check_relation(cnt, int(kw.get("let_frequency") or 0), kw.get("let_relation"))
    if instruction_id == "detectable_format:json_format":
        cand = text
        m = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", cand, flags=re.DOTALL | re.IGNORECASE)
        if m:
            cand = m.group(1).strip()
        try:
            json.loads(cand)
            return True
        except Exception:
            return False
    if instruction_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+\S+", text)
        return len(bullets) == int(kw.get("num_bullets") or 0)
    if instruction_id == "detectable_format:number_highlighted_sections":
        hits = re.findall(
            r"(?<!\*)\*\*\*[^*\n]+\*\*\*(?!\*)|(?<!\*)\*\*[^*\n]+\*\*(?!\*)|(?<!\*)\*[^*\n]+\*(?!\*)",
            text,
        )
        return len(hits) >= int(kw.get("num_highlights") or 1)
    if instruction_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", text))
    if instruction_id == "detectable_format:multiple_sections":
        splitter = str(kw.get("section_spliter") or "SECTION").strip()
        splitter = re.sub(r"\s+X$", "", splitter, flags=re.IGNORECASE).strip() or "SECTION"
        hits = re.findall(rf"(?i)\b{re.escape(splitter)}\s+\d+", text)
        return len(hits) >= int(kw.get("num_sections") or 1)
    if instruction_id == "detectable_format:constrained_response":
        low = text.lower()
        return sum(1 for opt in _CONSTRAINED_RESPONSES if opt in low) == 1
    if instruction_id == "detectable_content:number_placeholders":
        return len(re.findall(r"\[[^\[\]\n]+\]", text)) >= int(kw.get("num_placeholders") or 1)
    if instruction_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker") or "P.S.").strip()
        pat = re.escape(marker).replace(r"\.", r"\.?\s*")
        return bool(re.search(pat, text, flags=re.IGNORECASE))
    if instruction_id in ("change_case:english_capital", "change_case:english_uppercase"):
        return text == text.upper() and any(c.isalpha() for c in text)
    if instruction_id == "change_case:english_lowercase":
        return text == text.lower() and any(c.isalpha() for c in text)
    if instruction_id == "change_case:capital_word_frequency":
        caps = [w for w in re.findall(r"\b[A-Za-z]+\b", text) if w.isupper()]
        return _check_relation(len(caps), int(kw.get("capital_frequency") or 0), kw.get("capital_relation"))
    if instruction_id == "startend:end_checker":
        ep = str(kw.get("end_phrase") or "").strip().lower()
        if not ep:
            return False
        return text.lower().rstrip("\"' ").endswith(ep.rstrip("\"' "))
    if instruction_id == "startend:quotation":
        return len(text) >= 2 and text[0] == '"' and text[-1] == '"'
    if instruction_id == "combination:repeat_prompt":
        pr = str(kw.get("prompt_to_repeat") or "").strip().lower()
        if not pr:
            return False
        return text.lower().startswith(pr)
    if instruction_id == "combination:two_responses":
        parts = [p.strip() for p in re.split(r"\*{6,}", text)]
        return len(parts) == 2 and bool(parts[0]) and bool(parts[1]) and parts[0].lower() != parts[1].lower()
    if instruction_id == "language:response_language":
        return _detect_response_language(text, str(kw.get("language") or ""))
    return False


def verify_ifeval_row(response: str, row: dict[str, Any]) -> bool:
    """Return True iff every programmatic instruction in an IFEval row is strictly satisfied."""
    ids = list(row.get("instruction_id_list") or [])
    kws = list(row.get("kwargs") or [])
    if not ids or len(ids) != len(kws):
        return False
    return all(verify_ifeval_instruction(response, iid, kw or {}) for iid, kw in zip(ids, kws, strict=True))


def select_ifeval_items(rows: list[dict[str, Any]], limit: int = 128) -> list[dict[str, Any]]:
    """Select deterministic IFEval rows whose constraints are 100% covered by SUPPORTED_IFEVAL_IDS."""
    out: list[dict[str, Any]] = []
    for row in rows:
        ids = row.get("instruction_id_list") or []
        if ids and all(iid in SUPPORTED_IFEVAL_IDS for iid in ids):
            out.append(row)
            if len(out) >= limit:
                break
    return out


def grader_harness_sha256() -> str:
    """Deterministic SHA-256 digest of the canonical grading scripts, logged in every evaluation report."""
    h = hashlib.sha256()
    here = Path(__file__).resolve().parent
    for fname in ("eval_glimmer_suite.py", "eval_frontier_2026_vllm.py"):
        fp = here / fname
        if fp.exists():
            h.update(fname.encode("utf-8"))
            h.update(fp.read_bytes())
    return h.hexdigest()


def _vllm_complete_batch_with_reasons(
    vllm_url: str,
    model_name: str,
    prompts: list[str],
    *,
    max_new: int,
    do_sample: bool,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 42,
    stop_ids: list[int] | None = None,
) -> tuple[list[str], list[str]]:
    """Query an OpenAI-compatible vLLM ``/v1/completions`` endpoint using pure stdlib HTTP, returning finish_reasons."""
    order, inv = sort_indices_by_length(prompts)
    ordered_prompts = [prompts[i] for i in order]
    endpoint = vllm_url.rstrip("/") + "/v1/completions"
    payload: dict[str, Any] = {
        "model": model_name,
        "prompt": ordered_prompts,
        "max_tokens": max_new,
        "temperature": temperature if do_sample else 0.0,
        "top_p": top_p if do_sample else 1.0,
        "seed": seed,
        "skip_special_tokens": False,
    }
    if stop_ids:
        payload["stop_token_ids"] = stop_ids
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choices = sorted(data["choices"], key=lambda c: int(c.get("index", 0)))
    texts = [str(choices[inv[i]].get("text", "")) for i in range(len(prompts))]
    reasons = [str(choices[inv[i]].get("finish_reason") or "unknown") for i in range(len(prompts))]
    return texts, reasons


def _vllm_complete_batch(
    vllm_url: str,
    model_name: str,
    prompts: list[str],
    *,
    max_new: int,
    do_sample: bool,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 42,
    stop_ids: list[int] | None = None,
) -> list[str]:
    """Query an OpenAI-compatible vLLM ``/v1/completions`` endpoint using pure stdlib HTTP."""
    texts, _reasons = _vllm_complete_batch_with_reasons(
        vllm_url,
        model_name,
        prompts,
        max_new=max_new,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        stop_ids=stop_ids,
    )
    return texts


def certify_paired(
    outcomes_a: Sequence[int],
    outcomes_b: Sequence[int],
    *,
    seed: int = 42,
    item_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Exact paired certification of candidate A vs baseline B: exact two-sided McNemar p-value,
    10,000-resample paired bootstrap 95% CI, and order-invariant predictable GRAPA e-value
    (Waudby-Smith & Ramdas, 2024; baseline-conditioned variance shrinkage matching arah.eval.sequential)."""
    a = np.asarray(outcomes_a, dtype=np.int64)
    b = np.asarray(outcomes_b, dtype=np.int64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError(
            f"outcomes_a {a.shape} and outcomes_b {b.shape} must be non-empty 1-D arrays of equal length."
        )
    if not (np.all((a == 0) | (a == 1)) and np.all((b == 0) | (b == 1))):
        raise ValueError("outcomes_a and outcomes_b must contain strictly binary 0/1 indicators.")
    n = int(a.size)
    if item_ids is not None:
        if len(item_ids) != n or len(set(item_ids)) != n:
            raise ValueError(f"item_ids must contain {n} unique identifiers, got {len(item_ids)}.")
        order = sorted(
            range(n),
            key=lambda i: hashlib.sha256(f"{seed}:{item_ids[i]}".encode()).digest(),
        )
    else:
        order = np.random.default_rng(seed).permutation(n).tolist()

    diff = (a - b).astype(np.float64)
    wins = int(np.sum((a == 1) & (b == 0)))
    losses = int(np.sum((a == 0) & (b == 1)))
    discordant = wins + losses

    if discordant == 0:
        mcnemar_p = 1.0
    else:
        k = min(wins, losses)
        tail = sum(math.comb(discordant, i) for i in range(k + 1)) / (2.0**discordant)
        mcnemar_p = min(1.0, 2.0 * tail)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(10000, n))
    boot_means = diff[idx].mean(axis=1)
    ci_low, ci_high = float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))

    # Order-invariant baseline-conditioned predictable GRAPA e-process on x = (d + 1) / 2 in [0, 1],
    # m0 = 0.5, prior_var = 0.0625, c = 0.75 (exact match to arah.eval.sequential.grapa_eprocess).
    m0 = 0.5
    prior_var = 0.0625
    lam_cap = 0.75 / m0
    while lam_cap * m0 >= 1.0:
        lam_cap = math.nextafter(lam_cap, 0.0)
    mean_x = 0.0
    m2_x = 0.0
    log_e = 0.0
    log_e_comp = 0.0
    for t, pos in enumerate(order):
        x = min(1.0, max(0.0, 0.5 * (float(diff[pos]) + 1.0)))
        if t == 0:
            mu_hat = m0
            v_hat = prior_var
        else:
            n1 = float(t + 1)
            mu_hat = (m0 + float(t) * mean_x) / n1
            delta_m = mean_x - mu_hat
            ss = m2_x + float(t) * delta_m * delta_m
            v_hat = (prior_var / (n1 * n1) + ss) / n1
        gap = mu_hat - m0
        if gap <= 0.0:
            lam = 0.0
        else:
            denom = v_hat + gap * gap
            lam = min(lam_cap, gap / denom) if denom > 0.0 else lam_cap
        inc = math.log1p(lam * (x - m0))
        # Neumaier compensated summation for log-wealth.
        s = log_e + inc
        if abs(log_e) >= abs(inc):
            log_e_comp += (log_e - s) + inc
        else:
            log_e_comp += (inc - s) + log_e
        log_e = s
        # Welford online mean/M2 update after observing x.
        dx = x - mean_x
        mean_x += dx / float(t + 1)
        m2_x += dx * (x - mean_x)

    total_log_e = log_e + log_e_comp
    e_value = math.exp(min(total_log_e, 50.0))

    return {
        "n": n,
        "acc_a": round(float(a.mean()), 4),
        "acc_b": round(float(b.mean()), 4),
        "delta": round(float(diff.mean()), 4),
        "wins_a": wins,
        "losses_a": losses,
        "mcnemar_p_two_sided": round(mcnemar_p, 6),
        "bootstrap_95ci": [round(ci_low, 4), round(ci_high, 4)],
        "grapa_e_value": round(e_value, 4),
        "log_grapa_e": round(total_log_e, 4),
    }


BENCHMARK_ALIASES: dict[str, str] = {
    "gpqa": "gpqa_diamond",
    "gpqa-diamond": "gpqa_diamond",
    "math": "math500",
    "mmlu": "mmlu_pro",
}
KNOWN_BENCHMARKS = frozenset({"math500", "aime24", "aime25", "humaneval", "gpqa_diamond", "mmlu_pro", "ifeval"})


def normalize_benchmark_names(raw: str) -> set[str]:
    """Resolve CLI benchmark aliases (e.g. ``gpqa`` -> ``gpqa_diamond``) and reject unknown names loudly."""
    resolved: set[str] = set()
    unknown: list[str] = []
    for tok in raw.split(","):
        key = tok.strip().lower()
        if not key:
            continue
        canon = BENCHMARK_ALIASES.get(key, key)
        if canon not in KNOWN_BENCHMARKS:
            unknown.append(tok.strip())
        else:
            resolved.add(canon)
    if unknown:
        raise ValueError(f"Unknown benchmark names {unknown}; supported: {sorted(KNOWN_BENCHMARKS)}")
    return resolved


def decompose_strict_vs_flexible(
    base_flex: Sequence[int],
    base_strict: Sequence[int],
    cand_flex: Sequence[int],
    cand_strict: Sequence[int],
) -> dict[str, Any]:
    """Tufa Labs strict-vs-flexible decomposition: separates genuine reasoning wins (``flex_incorrect -> strict_correct``)
    from formatting-only wins (``flex_correct -> strict_correct``) with exact accounting conservation."""
    n = len(base_flex)
    if not (len(base_strict) == len(cand_flex) == len(cand_strict) == n):
        raise ValueError("All four outcome vectors must share identical length.")
    for name, seq in (
        ("base_flex", base_flex),
        ("base_strict", base_strict),
        ("cand_flex", cand_flex),
        ("cand_strict", cand_strict),
    ):
        for v in seq:
            if v not in (0, 1):
                raise ValueError(f"{name} must contain binary 0/1 outcomes, got {v!r}")
    for i in range(n):
        if base_strict[i] > base_flex[i] or cand_strict[i] > cand_flex[i]:
            raise ValueError(f"Strict outcome cannot exceed flexible outcome at index {i}.")

    reasoning_wins = 0
    formatting_wins = 0
    strict_losses = 0
    both_strict = 0
    for bf, bs, _cf, cs in zip(base_flex, base_strict, cand_flex, cand_strict, strict=True):
        if bs == 0 and cs == 1:
            if bf == 0:
                reasoning_wins += 1
            else:
                formatting_wins += 1
        elif bs == 1 and cs == 0:
            strict_losses += 1
        elif bs == 1 and cs == 1:
            both_strict += 1
    total_wins = reasoning_wins + formatting_wins
    return {
        "n": n,
        "base_strict_rate": round(sum(base_strict) / max(1, n), 4),
        "cand_strict_rate": round(sum(cand_strict) / max(1, n), 4),
        "base_flex_rate": round(sum(base_flex) / max(1, n), 4),
        "cand_flex_rate": round(sum(cand_flex) / max(1, n), 4),
        "strict_wins_from_flex_incorrect": reasoning_wins,
        "strict_wins_from_flex_correct": formatting_wins,
        "strict_losses": strict_losses,
        "both_strict": both_strict,
        "net_strict_gain": total_wins - strict_losses,
        "genuine_reasoning_share": round(reasoning_wins / total_wins, 4) if total_wins > 0 else 0.0,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate Muse-Glimmer-30B base or LoRA adapters on sealed benchmarks.")
    p.add_argument("--model_name_or_path", default=DEFAULT_MODEL_ID)
    p.add_argument("--model_revision", default=DEFAULT_MODEL_REV)
    p.add_argument("--adapter_path", default=None, help="Optional stock PEFT LoRA adapter directory or HF repo.")
    p.add_argument("--chat_template", default=DEFAULT_TEMPLATE)
    p.add_argument("--attn_implementation", default="sdpa")
    p.add_argument("--benchmarks", default="math500,aime24,aime25,humaneval,gpqa_diamond,mmlu_pro,ifeval")
    p.add_argument("--math_offset", type=int, default=0)
    p.add_argument("--math_limit", type=int, default=500)
    p.add_argument("--math_max_new", type=int, default=768)
    p.add_argument("--aime_max_new", type=int, default=1536)
    p.add_argument("--gpqa_max_new", type=int, default=1024)
    p.add_argument("--effort_override", default=None, choices=["low", "medium", "high", "xhigh"])
    p.add_argument("--dual_cap", action="store_true", help="Also run 4096t generous-cap passes on MATH/AIME/GPQA.")
    p.add_argument("--humaneval_limit", type=int, default=164)
    p.add_argument("--gpqa_limit", type=int, default=198)
    p.add_argument("--mmlu_limit", type=int, default=128)
    p.add_argument("--ifeval_limit", type=int, default=541)
    p.add_argument("--pass_k", type=int, default=4)
    p.add_argument("--multi_math_limit", type=int, default=100)
    p.add_argument("--seed", type=int, default=None, help="Optional single seed (overrides --seeds).")
    p.add_argument("--seeds", default="42,137,2026")
    p.add_argument("--vllm_url", default=None, help="Optional OpenAI-compatible vLLM base URL.")
    p.add_argument("--vllm_model", default=None, help="Served model/LoRA name when using --vllm_url.")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--output_json", default=None)
    p.add_argument("--compare_baseline", default=None, help="Baseline JSON report for paired certification.")
    p.add_argument("--compare_candidate", default=None, help="Candidate JSON report for paired certification.")
    return p


def _compare_reports(baseline_path: str, candidate_path: str) -> dict[str, Any]:
    base = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    cand = json.loads(Path(candidate_path).read_text(encoding="utf-8"))
    out: dict[str, Any] = {}
    pooled_a: list[int] = []
    pooled_b: list[int] = []
    for key in (
        "math500_greedy",
        "aime24_greedy",
        "aime25_greedy",
        "humaneval_greedy",
        "gpqa_diamond_greedy",
        "mmlu_pro_greedy",
        "ifeval_greedy",
    ):
        if key in base and key in cand and "outcomes" in base[key] and "outcomes" in cand[key]:
            out[key] = certify_paired(cand[key]["outcomes"], base[key]["outcomes"])
            if "strict_outcomes" in base[key] and "strict_outcomes" in cand[key]:
                out[key]["strict_vs_flex"] = decompose_strict_vs_flexible(
                    base[key]["outcomes"],
                    base[key]["strict_outcomes"],
                    cand[key]["outcomes"],
                    cand[key]["strict_outcomes"],
                )
            pooled_a.extend(cand[key]["outcomes"])
            pooled_b.extend(base[key]["outcomes"])
    if pooled_a:
        out["pooled_all"] = certify_paired(pooled_a, pooled_b)
    return out


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.compare_baseline and args.compare_candidate:
        report = _compare_reports(args.compare_baseline, args.compare_candidate)
        print(json.dumps(report, indent=2))
        if args.output_json:
            Path(args.output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 0

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, revision=args.model_revision)
    if args.chat_template and Path(args.chat_template).exists():
        tokenizer.chat_template = Path(args.chat_template).read_text(encoding="utf-8")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    stop_ids = sorted(
        {
            tid
            for tid in (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot|>"))
            if isinstance(tid, int) and tid >= 0
        }
    )
    stop_set = set(stop_ids)

    def _trim(ids_1d: torch.Tensor) -> torch.Tensor:
        vals = ids_1d.tolist()
        end = len(vals)
        for idx_t, tok_id in enumerate(vals):
            if tok_id in stop_set or tok_id == tokenizer.pad_token_id:
                end = idx_t + 1 if tok_id in stop_set else idx_t
                break
        return ids_1d[:end]

    def _render(user_text: str, effort: str = "low") -> str:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=effort,
        )

    vllm_url = args.vllm_url
    vllm_model = args.vllm_model or args.adapter_path or args.model_name_or_path
    model = None
    if not vllm_url:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_name_or_path,
            revision=args.model_revision,
            dtype=torch.bfloat16,
            attn_implementation=args.attn_implementation,
            device_map="cuda:0",
        ).eval()
        if args.adapter_path:
            model = PeftModel.from_pretrained(model, args.adapter_path).eval()

    benchmarks = normalize_benchmark_names(args.benchmarks)
    seeds = (
        (int(args.seed),)
        if args.seed is not None
        else tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    )
    report: dict[str, Any] = {
        "model": args.model_name_or_path,
        "revision": args.model_revision,
        "adapter_path": args.adapter_path,
        "vllm_url": vllm_url,
        "seeds": list(seeds),
        "grader_sha256": grader_harness_sha256(),
    }

    def _generate_batch(
        batch_txt: list[str],
        *,
        max_length: int,
        max_new: int,
        do_sample: bool,
        seed: int = 42,
    ) -> tuple[list[str], list[list[int]], list[str]]:
        if vllm_url:
            texts, reasons = _vllm_complete_batch_with_reasons(
                vllm_url,
                vllm_model,
                batch_txt,
                max_new=max_new,
                do_sample=do_sample,
                seed=seed,
                stop_ids=stop_ids,
            )
            tok_lists = [tokenizer.encode(t, add_special_tokens=False) for t in texts]
            return texts, tok_lists, reasons
        assert model is not None
        order, inv = sort_indices_by_length(batch_txt)
        ordered_txt = [batch_txt[i] for i in order]
        enc = tokenizer(ordered_txt, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(
            "cuda:0"
        )
        in_len = enc["input_ids"].shape[1]
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new,
            "do_sample": do_sample,
            "eos_token_id": stop_ids,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = 0.7
            gen_kwargs["top_p"] = 0.95
        with torch.inference_mode():
            gen = model.generate(**enc, **gen_kwargs)
        texts_ord: list[str] = []
        toks_ord: list[list[int]] = []
        reasons_ord: list[str] = []
        for j in range(len(ordered_txt)):
            out_ids = _trim(gen[j, in_len:])
            tlist = out_ids.tolist()
            toks_ord.append(tlist)
            texts_ord.append(tokenizer.decode(out_ids, skip_special_tokens=False))
            hit_stop = bool(tlist and tlist[-1] in stop_set) or len(tlist) < max_new
            reasons_ord.append("stop" if hit_stop else "length")
        return (
            [texts_ord[inv[i]] for i in range(len(batch_txt))],
            [toks_ord[inv[i]] for i in range(len(batch_txt))],
            [reasons_ord[inv[i]] for i in range(len(batch_txt))],
        )

    def _eval_math_greedy(items: list[dict[str, Any]], *, effort: str, max_new: int) -> dict[str, Any]:
        prompts = [
            _render(
                "Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\n"
                + x["problem"],
                effort=effort,
            )
            for x in items
        ]
        outcomes: list[int] = []
        strict_outcomes: list[int] = []
        tok_lens: list[int] = []
        closed_flags: list[bool] = []
        for start in range(0, len(prompts), args.batch_size):
            batch_txt = prompts[start : start + args.batch_size]
            raws, tids, freasons = _generate_batch(batch_txt, max_length=1024, max_new=max_new, do_sample=False)
            for j, (raw_sp, out_toks, fr) in enumerate(zip(raws, tids, freasons, strict=True)):
                tok_lens.append(len(out_toks))
                reasoning, content = parse_muse_generation(raw_sp)
                closed = is_closed(content, fr)
                closed_flags.append(closed)
                pred_strict = extract_boxed(content) if closed else None
                pred = extract_boxed(content) or extract_boxed(reasoning)
                gold = items[start + j]["answer"]
                outcomes.append(1 if math_equal(pred, gold) else 0)
                strict_outcomes.append(
                    1 if (closed and pred_strict is not None and math_equal(pred_strict, gold)) else 0
                )
        n_tot = max(1, len(items))
        return {
            "n": len(items),
            "pass_at_1": round(float(np.mean(outcomes)), 4) if outcomes else 0.0,
            "strict_content_boxed_pass1": round(float(np.mean(strict_outcomes)), 4) if strict_outcomes else 0.0,
            "content_closed_rate": round(sum(closed_flags) / n_tot, 4),
            "closed_flags": closed_flags,
            "correct": int(sum(outcomes)),
            "mean_tokens": round(float(np.mean(tok_lens)), 1) if tok_lens else 0.0,
            "outcomes": outcomes,
            "strict_outcomes": strict_outcomes,
        }

    def _eval_math_multi(
        items: list[dict[str, Any]], *, effort: str, max_new: int, use_seeds: tuple[int, ...]
    ) -> dict[str, Any]:
        prompts = [
            _render(
                "Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\n"
                + x["problem"],
                effort=effort,
            )
            for x in items
        ]
        per_seed_pk: list[float] = []
        per_seed_ak: list[float] = []
        all_tok_lists: list[list[int]] = []
        for s_idx, seed in enumerate(use_seeds):
            torch.manual_seed(seed)
            flat_txt = [p for p in prompts for _ in range(args.pass_k)]
            flat_gold = [x["answer"] for x in items for _ in range(args.pass_k)]
            hits = [[0] * args.pass_k for _ in range(len(items))]
            for start in range(0, len(flat_txt), args.batch_size):
                batch_txt = flat_txt[start : start + args.batch_size]
                raws, tids, _freasons = _generate_batch(
                    batch_txt, max_length=1024, max_new=max_new, do_sample=True, seed=seed
                )
                for j, (raw_sp, out_toks) in enumerate(zip(raws, tids, strict=True)):
                    if s_idx == 0:
                        all_tok_lists.append(out_toks)
                    reasoning, content = parse_muse_generation(raw_sp)
                    pred = extract_boxed(content) or extract_boxed(reasoning)
                    gidx = start + j
                    hits[gidx // args.pass_k][gidx % args.pass_k] = 1 if math_equal(pred, flat_gold[gidx]) else 0
            per_seed_pk.append(float(np.mean([1 if any(g) else 0 for g in hits])))
            per_seed_ak.append(float(np.mean([x for g in hits for x in g])))
        return {
            "n": len(items),
            "k": args.pass_k,
            "pass_at_k_mean": round(float(np.mean(per_seed_pk)), 4),
            "pass_at_k_std": round(float(np.std(per_seed_pk)), 4),
            "avg_at_k_mean": round(float(np.mean(per_seed_ak)), 4),
            "distinct_4": round(distinct_n(all_tok_lists, 4), 4),
        }

    if "math500" in benchmarks:
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        end = min(len(ds), args.math_offset + args.math_limit)
        items = [
            {"problem": ds[i]["problem"], "answer": str(ds[i]["answer"]).strip()} for i in range(args.math_offset, end)
        ]
        math_eff = args.effort_override or "low"
        report["math500_greedy"] = _eval_math_greedy(items, effort=math_eff, max_new=args.math_max_new)
        if args.dual_cap:
            report["math500_greedy_4096"] = _eval_math_greedy(
                items, effort=args.effort_override or "high", max_new=4096
            )
        if args.pass_k > 1 and args.multi_math_limit > 0:
            report["math500_multi"] = _eval_math_multi(
                items[: args.multi_math_limit], effort=math_eff, max_new=args.math_max_new, use_seeds=seeds
            )

    if "aime24" in benchmarks:
        ds = load_dataset("HuggingFaceH4/aime_2024", split="train")
        items = [{"problem": row["problem"], "answer": str(row["answer"]).strip()} for row in ds]
        aime_eff = args.effort_override or "medium"
        report["aime24_greedy"] = _eval_math_greedy(items, effort=aime_eff, max_new=args.aime_max_new)
        if args.dual_cap:
            report["aime24_greedy_4096"] = _eval_math_greedy(
                items, effort=args.effort_override or "xhigh", max_new=4096
            )
        if args.pass_k > 1:
            report["aime24_multi"] = _eval_math_multi(
                items, effort=aime_eff, max_new=args.aime_max_new, use_seeds=(seeds[0],)
            )

    if "aime25" in benchmarks:
        ds = load_dataset("math-ai/aime25", split="test")
        items = [{"problem": row["problem"], "answer": str(row["answer"]).strip()} for row in ds]
        aime_eff = args.effort_override or "medium"
        report["aime25_greedy"] = _eval_math_greedy(items, effort=aime_eff, max_new=args.aime_max_new)
        if args.dual_cap:
            report["aime25_greedy_4096"] = _eval_math_greedy(
                items, effort=args.effort_override or "xhigh", max_new=4096
            )
        if args.pass_k > 1:
            report["aime25_multi"] = _eval_math_multi(
                items, effort=aime_eff, max_new=args.aime_max_new, use_seeds=(seeds[0],)
            )

    if "gpqa_diamond" in benchmarks:
        ds = load_dataset("fingertap/GPQA-Diamond", split="test")
        items = [ds[i] for i in range(min(args.gpqa_limit, len(ds)))]

        def _eval_gpqa(*, effort: str, max_new: int) -> dict[str, Any]:
            prompts = [
                _render(
                    "Answer the following graduate-level science multiple-choice question. Reason carefully step by step, "
                    "then put ONLY the single capital letter (A, B, C, or D) of the correct option inside \\boxed{}.\n\n"
                    + str(row["question"]),
                    effort=effort,
                )
                for row in items
            ]
            outcomes_g: list[int] = []
            strict_g: list[int] = []
            tok_lens_g: list[int] = []
            closed_flags_g: list[bool] = []
            for start in range(0, len(prompts), args.batch_size):
                batch_txt = prompts[start : start + args.batch_size]
                raws, tids, freasons = _generate_batch(batch_txt, max_length=2048, max_new=max_new, do_sample=False)
                for j, (raw_sp, out_toks, fr) in enumerate(zip(raws, tids, freasons, strict=True)):
                    tok_lens_g.append(len(out_toks))
                    reasoning, content = parse_muse_generation(raw_sp)
                    closed = is_closed(content, fr)
                    closed_flags_g.append(closed)
                    gold = str(items[start + j]["answer"]).strip().upper()
                    pred = extract_mcq_letter(content, reasoning)
                    pred_strict = extract_mcq_letter(content, "") if closed else None
                    outcomes_g.append(1 if pred == gold else 0)
                    strict_g.append(1 if (closed and pred_strict == gold) else 0)
            return {
                "n": len(items),
                "pass_at_1": round(float(np.mean(outcomes_g)), 4) if outcomes_g else 0.0,
                "strict_content_boxed_pass1": round(float(np.mean(strict_g)), 4) if strict_g else 0.0,
                "content_closed_rate": round(sum(closed_flags_g) / max(1, len(items)), 4),
                "closed_flags": closed_flags_g,
                "mean_tokens": round(float(np.mean(tok_lens_g)), 1) if tok_lens_g else 0.0,
                "correct": int(sum(outcomes_g)),
                "outcomes": outcomes_g,
                "strict_outcomes": strict_g,
            }

        report["gpqa_diamond_greedy"] = _eval_gpqa(effort=args.effort_override or "medium", max_new=args.gpqa_max_new)
        if args.dual_cap:
            report["gpqa_diamond_greedy_4096"] = _eval_gpqa(effort=args.effort_override or "xhigh", max_new=4096)

    if "humaneval" in benchmarks:
        ds = load_dataset("openai/openai_humaneval", split="test")
        items = [ds[i] for i in range(min(args.humaneval_limit, len(ds)))]
        prompts = [
            _render(
                "Complete the following Python function cleanly and accurately. "
                "Return the complete function implementation inside a single ```python ... ``` code block.\n\n"
                f"```python\n{row['prompt']}\n```",
                effort="low",
            )
            for row in items
        ]
        outcomes: list[int] = []
        for start in range(0, len(prompts), args.batch_size):
            batch_txt = prompts[start : start + args.batch_size]
            raws, _tids, freasons = _generate_batch(batch_txt, max_length=640, max_new=512, do_sample=False)
            for j, (raw_sp, fr) in enumerate(zip(raws, freasons, strict=True)):
                _r, content = parse_muse_generation(raw_sp)
                if not is_closed(content, fr):
                    outcomes.append(0)
                    continue
                code = extract_python_code(content)
                row = items[start + j]
                entry = row["entry_point"]
                if f"def {entry}" not in code:
                    code = row["prompt"] + "\n" + code
                outcomes.append(1 if run_python_script(code + "\n\n" + row["test"] + f"\n\ncheck({entry})\n") else 0)
        report["humaneval_greedy"] = {
            "n": len(items),
            "pass_at_1": round(float(np.mean(outcomes)), 4) if outcomes else 0.0,
            "correct": int(sum(outcomes)),
            "outcomes": outcomes,
        }

    if "mmlu_pro" in benchmarks:
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        items = select_mmlu_nonstem(list(ds), limit=args.mmlu_limit)
        letters = "ABCDEFGHIJ"
        prompts = [
            _render(
                "Answer the following multiple-choice question. Reason concisely, then put ONLY the single "
                "capital letter of the correct option inside \\boxed{}.\n\n"
                f"Question: {row['question']}\n\nOptions:\n"
                + "\n".join(f"{letters[k]}. {opt}" for k, opt in enumerate(row["options"][:10])),
                effort="low",
            )
            for row in items
        ]
        outcomes = []
        for start in range(0, len(prompts), args.batch_size):
            batch_txt = prompts[start : start + args.batch_size]
            raws, _tids, freasons = _generate_batch(batch_txt, max_length=1024, max_new=512, do_sample=False)
            for j, (raw_sp, fr) in enumerate(zip(raws, freasons, strict=True)):
                reasoning, content = parse_muse_generation(raw_sp)
                pred = extract_mcq_letter(content, reasoning) if is_closed(content, fr) else None
                outcomes.append(1 if pred == str(items[start + j]["answer"]).strip().upper() else 0)
        report["mmlu_pro_greedy"] = {
            "n": len(items),
            "pass_at_1": round(float(np.mean(outcomes)), 4) if outcomes else 0.0,
            "correct": int(sum(outcomes)),
            "outcomes": outcomes,
        }

    if "ifeval" in benchmarks:
        ds = load_dataset("google/IFEval", split="train")
        items = select_ifeval_items(list(ds), limit=args.ifeval_limit)
        prompts = [_render(str(row["prompt"]), effort="low") for row in items]
        outcomes = []
        boxed_leak = 0
        atem_leak = 0
        for start in range(0, len(prompts), args.batch_size):
            batch_txt = prompts[start : start + args.batch_size]
            raws, _tids, freasons = _generate_batch(batch_txt, max_length=1024, max_new=768, do_sample=False)
            for j, (raw_sp, fr) in enumerate(zip(raws, freasons, strict=True)):
                _r, content = parse_muse_generation(raw_sp)
                if "\\boxed{" in content:
                    boxed_leak += 1
                if "<atem:" in content:
                    atem_leak += 1
                outcomes.append(1 if (is_closed(content, fr) and verify_ifeval_row(content, items[start + j])) else 0)
        report["ifeval_greedy"] = {
            "n": len(items),
            "pass_at_1": round(float(np.mean(outcomes)), 4) if outcomes else 0.0,
            "correct": int(sum(outcomes)),
            "spurious_boxed_rate": round(boxed_leak / max(1, len(items)), 4),
            "spurious_atem_rate": round(atem_leak / max(1, len(items)), 4),
            "outcomes": outcomes,
        }

    report["elapsed_sec"] = round(time.time() - t0, 1)
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    compact = {
        k: ({sk: sv for sk, sv in v.items() if sk != "outcomes"} if isinstance(v, dict) else v)
        for k, v in report.items()
    }
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
