#!/usr/bin/env python
"""Zero-contamination multi-effort multi-domain RLVR prompt pool and verifiers for meta-models/Muse-Glimmer-30B.

Builds 1,600 4-layer contamination-audited prompts across six domains (low/medium math, Firecrawl+Tavily frontier
physics/Euler, PhD science MCQ/numeric, Python unit-test execution, non-STEM MCQ, and programmatic IF constraints)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None  # type: ignore[assignment]

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.ft_meta.audit_contamination import ContaminationAuditor  # noqa: E402
from scripts.ft_meta.build_v4_effort_rft_dataset import strip_markdown_noise  # noqa: E402
from scripts.ft_meta.eval_glimmer_suite import (  # noqa: E402
    extract_boxed,
    extract_mcq_letter,
    extract_python_code,
    math_equal,
    run_python_script,
)

_IF_TOPICS = (
    "tidal energy conversion in coastal estuaries",
    "distributed consensus in fault-tolerant databases",
    "thermoelectric cooling in solid-state electronics",
    "urban microclimate mitigation with reflective pavements",
    "enzyme kinetics under competitive inhibition",
    "error-correcting LDPC codes in satellite links",
    "battery thermal runaway prevention in electric vehicles",
    "zero-knowledge proof verification latency",
    "ocean acidification effects on calcifying plankton",
    "cache coherence protocols in many-core processors",
    "aerodynamic drag reduction on high-speed trains",
    "CRISPR base editing specificity challenges",
    "floating offshore wind turbine mooring dynamics",
    "cryptographic hash collision resistance",
    "adaptive optics in ground-based telescopes",
    "superconducting magnet quench protection",
    "compiler register allocation via graph coloring",
    "photovoltaic perovskite moisture stability",
    "seismic base isolation for hospital buildings",
    "reinforcement learning reward shaping pitfalls",
    "desalination reverse osmosis membrane fouling",
    "quantum key distribution decoy-state protocols",
    "autonomous drone visual-inertial odometry",
    "microfluidic lab-on-a-chip mixing efficiency",
    "geothermal enhanced reservoir stimulation",
    "acoustic metamaterials for aircraft noise control",
    "memory-safe systems programming with ownership types",
    "electrochemical carbon dioxide capture selectivity",
    "high-altitude stratospheric balloon station-keeping",
    "biodegradable polymer hydrolysis kinetics",
)


def generate_programmatic_if_prompts(n: int = 200, seed: int = 2026) -> list[dict[str, Any]]:
    """Generate deterministic programmatic instruction-following RLVR prompts with 10 distinct verifiable types."""
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for i in range(n):
        topic = _IF_TOPICS[i % len(_IF_TOPICS)]
        variant = i // len(_IF_TOPICS)
        kind = i % 10
        if kind == 0:
            k_bul = 3 + (variant % 3)
            up = (
                f"Explain {topic} concisely. Format your entire response as exactly {k_bul} markdown bullet points, "
                f"each starting with '- ' on its own line, with no introductory or concluding text outside the bullets."
            )
            spec: dict[str, Any] = {"type": "exact_bullets", "k": k_bul}
        elif kind == 1:
            lo, hi = 55 + 5 * (variant % 3), 95 + 5 * (variant % 3)
            kw = rng.choice(["efficiency", "mechanism", "constraint", "stability", "tradeoff", "scaling"])
            up = (
                f"Write a clear explanation of {topic}. Your entire response must be strictly between {lo} and {hi} "
                f"words long, and must include the exact word '{kw}' at least twice (case-insensitive)."
            )
            spec = {"type": "word_bounds_kw", "lo": lo, "hi": hi, "kw": kw, "min_cnt": 2}
        elif kind == 2:
            forb = rng.choice(
                [
                    ["very", "really", "actually"],
                    ["important", "however", "simply"],
                    ["system", "process", "basic"],
                    ["often", "usually", "many"],
                ]
            )
            n_para = 2 + (variant % 2)
            up = (
                f"Summarize key engineering challenges in {topic}. Write exactly {n_para} paragraphs separated by a "
                f"single blank line (no headings or bullet lists). Do NOT use any of these forbidden words anywhere "
                f"in your response: {', '.join(forb)}."
            )
            spec = {"type": "forb_paras", "forb": forb, "n_para": n_para}
        elif kind == 3:
            keys = ["topic", "primary_challenge", "mitigation", "key_metric"]
            up = (
                f"Provide a structured technical summary of {topic}. Output ONLY a single valid JSON object "
                f"(no markdown code fences and no extra prose before or after the JSON) containing exactly these "
                f"4 top-level string keys: {', '.join(keys)}."
            )
            spec = {"type": "strict_json", "keys": keys}
        elif kind == 4:
            closer = rng.choice(["End of technical brief.", "Summary complete.", "Analysis concluded."])
            up = (
                f"Give a brief overview of {topic}. Start your response with a short title enclosed in double angle "
                f"brackets like <<Title>> on the first line, keep total length under 110 words, and end your response "
                f"with the exact final sentence: {closer}"
            )
            spec = {"type": "title_closer", "closer": closer, "max_words": 110}
        elif kind == 5:
            n_sent = 3 + (variant % 2)
            phrase = rng.choice(["In practice,", "Key limits include", "Recent designs rely on"])
            up = (
                f"Describe {topic} in plain prose (no lists or headings). Write exactly {n_sent} sentences "
                f"(each ending with '.', '!', or '?'), and include the exact phrase \"{phrase}\" somewhere in your text."
            )
            spec = {"type": "exact_sentences_phrase", "n_sent": n_sent, "phrase": phrase}
        elif kind == 6:
            k_num = 3 + (variant % 3)
            up = (
                f"List the top technical considerations for {topic}. First line must be an ALL-CAPS heading "
                f"(letters/spaces/hyphens only, at least 2 words), followed by exactly {k_num} numbered lines "
                f"starting with '1. ', '2. ', ..., '{k_num}. ' and nothing else."
            )
            spec = {"type": "caps_header_numbered", "k": k_num}
        elif kind == 7:
            k_bul = 3 + (variant % 2)
            up = (
                f"Explain {topic} without using any commas anywhere in your entire response. "
                f"Format your response as exactly {k_bul} bullet lines starting with '* ' and no extra paragraphs."
            )
            spec = {"type": "no_comma_star_bullets", "k": k_bul}
        elif kind == 8:
            sec1, sec2 = "Overview", "Engineering Tradeoffs"
            min_w = 70
            up = (
                f"Write a short technical note on {topic} with at least {min_w} words total. "
                f"Include exactly two markdown level-2 headings: '## {sec1}' and '## {sec2}' (in that order), "
                f"with non-empty content under each heading."
            )
            spec = {"type": "two_h2_sections", "h1": sec1, "h2": sec2, "min_words": min_w}
        else:
            opener = rng.choice(["Technical note:", "Brief overview:", "Executive summary:"])
            closer = rng.choice(["Verified.", "End of note.", "Done."])
            up = (
                f"Summarize {topic} concisely in at most 85 words. Your response must start with the exact prefix "
                f'"{opener}" and end with the exact suffix "{closer}".'
            )
            spec = {"type": "opener_closer_maxw", "opener": opener, "closer": closer, "max_words": 85}
        out.append(
            {
                "domain": "rlvr_if_constraints",
                "verifier": "if_constraints",
                "effort": "low",
                "user_prompt": up,
                "answer": json.dumps(spec),
            }
        )
    return out


def generate_multiconstraint_if_prompts(n: int = 350, seed: int = 2027) -> list[dict[str, Any]]:
    """Generate harder multi-constraint IF RLVR prompts combining 2-3 simultaneous verifiable constraints per prompt."""
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    angles = (
        "design constraints",
        "failure modes",
        "scaling limits",
        "thermal tradeoffs",
        "cost drivers",
        "field deployment risks",
        "calibration challenges",
        "materials bottlenecks",
        "control loops",
        "reliability margins",
        "energy losses",
        "measurement errors",
    )
    for i in range(n):
        topic = _IF_TOPICS[i % len(_IF_TOPICS)]
        angle = angles[(i // len(_IF_TOPICS)) % len(angles)]
        kind = i % 6
        if kind == 0:
            k_bul = 4 + (i % 2)
            kw = rng.choice(["efficiency", "margin", "stability", "latency", "tradeoff"])
            forb = rng.choice([["very", "really", "simply"], ["important", "however", "often"]])
            up = (
                f"Analyze {angle} in {topic}. Follow ALL three rules strictly: "
                f"(1) Format your entire response as exactly {k_bul} markdown bullet lines starting with '- ' "
                f"(no intro or outro text). "
                f"(2) Include the exact word '{kw}' at least twice (case-insensitive). "
                f"(3) Do NOT use any of these forbidden words anywhere: {', '.join(forb)}."
            )
            spec: dict[str, Any] = {
                "type": "multi",
                "checks": [
                    {"type": "exact_bullets", "k": k_bul},
                    {"type": "word_bounds_kw", "lo": 35, "hi": 180, "kw": kw, "min_cnt": 2},
                    {"type": "no_forbidden", "forb": forb},
                ],
            }
        elif kind == 1:
            n_para = 2
            lo, hi = 80, 125
            forb = rng.choice([["very", "really", "actually"], ["system", "process", "basic"]])
            closer = rng.choice(["End of assessment.", "Review concluded.", "Brief finalized."])
            up = (
                f"Discuss {angle} in {topic}. Follow ALL rules strictly: "
                f"(1) Write exactly {n_para} plain paragraphs separated by a single blank line (no headings or bullets). "
                f"(2) Total length must be strictly between {lo} and {hi} words. "
                f"(3) Do NOT use any of these forbidden words: {', '.join(forb)}. "
                f'(4) End your response with the exact final sentence: "{closer}"'
            )
            spec = {
                "type": "multi",
                "checks": [
                    {"type": "forb_paras", "forb": forb, "n_para": n_para},
                    {"type": "word_bounds_only", "lo": lo, "hi": hi},
                    {"type": "ends_with", "closer": closer},
                ],
            }
        elif kind == 2:
            keys = ["topic", "bottleneck", "mitigation", "metric"]
            forb = rng.choice([["very", "really"], ["simply", "basically"]])
            up = (
                f"Summarize {angle} in {topic}. Follow ALL rules strictly: "
                f"(1) Output ONLY a single valid JSON object (no markdown fences, no extra prose) with exactly these "
                f"4 top-level string keys: {', '.join(keys)}. "
                f"(2) Every value must be between 6 and 22 words long. "
                f"(3) Do NOT use any commas inside any JSON string value and do NOT use: {', '.join(forb)}."
            )
            spec = {
                "type": "multi",
                "checks": [
                    {"type": "strict_json_vals", "keys": keys, "min_w": 6, "max_w": 22, "no_commas": True},
                    {"type": "no_forbidden", "forb": forb},
                ],
            }
        elif kind == 3:
            k_num = 4
            closer = rng.choice(["End of checklist.", "Checklist complete."])
            up = (
                f"Outline {angle} in {topic}. Follow ALL rules strictly: "
                f"(1) First line must be an ALL-CAPS heading of at least 2 words. "
                f"(2) Next {k_num} lines must be numbered '1. ' through '{k_num}. '. "
                f'(3) Final line must be the exact standalone sentence: "{closer}" '
                f"(4) Do NOT use any commas anywhere in your entire response."
            )
            spec = {
                "type": "multi",
                "checks": [
                    {"type": "caps_numbered_closer", "k": k_num, "closer": closer},
                    {"type": "no_commas_anywhere"},
                ],
            }
        elif kind == 4:
            sec1, sec2 = "Failure Mechanisms", "Mitigation Controls"
            kw = rng.choice(["constraint", "stability", "margin", "threshold"])
            forb = rng.choice([["however", "actually", "very"], ["often", "usually", "many"]])
            up = (
                f"Write a concise note on {angle} in {topic}. Follow ALL rules strictly: "
                f"(1) Include exactly two level-2 markdown headings: '## {sec1}' and '## {sec2}' in that order. "
                f"(2) Total word count must be strictly between 85 and 135 words. "
                f"(3) Include the exact word '{kw}' at least twice (case-insensitive). "
                f"(4) Do NOT use any of these forbidden words: {', '.join(forb)}."
            )
            spec = {
                "type": "multi",
                "checks": [
                    {"type": "two_h2_sections", "h1": sec1, "h2": sec2, "min_words": 85},
                    {"type": "word_bounds_kw", "lo": 85, "hi": 135, "kw": kw, "min_cnt": 2},
                    {"type": "no_forbidden", "forb": forb},
                ],
            }
        else:
            n_sent = 4
            opener = rng.choice(["Technical note:", "Engineering brief:", "Risk summary:"])
            closer = rng.choice(["Verified.", "Concluded."])
            forb = rng.choice([["very", "really", "just"], ["important", "simply", "often"]])
            up = (
                f"Summarize {angle} in {topic} in plain prose (no lists or headings). Follow ALL rules strictly: "
                f'(1) Start with the exact prefix "{opener}" and end with the exact suffix "{closer}". '
                f"(2) Write exactly {n_sent} sentences total (counting the final short suffix sentence). "
                f"(3) Total length must be strictly between 50 and 90 words. "
                f"(4) Do NOT use any of these forbidden words: {', '.join(forb)}."
            )
            spec = {
                "type": "multi",
                "checks": [
                    {"type": "opener_closer_maxw", "opener": opener, "closer": closer, "max_words": 90},
                    {"type": "word_bounds_only", "lo": 50, "hi": 90},
                    {"type": "exact_sentences_only", "n_sent": n_sent},
                    {"type": "no_forbidden", "forb": forb},
                ],
            }
        out.append(
            {
                "domain": "rlvr_if_multi_low",
                "verifier": "if_constraints",
                "effort": "low",
                "user_prompt": up,
                "answer": json.dumps(spec),
            }
        )
    return out


def _verify_single_if_check(text: str, spec: dict[str, Any]) -> bool:
    t = spec["type"]
    if t == "no_forbidden":
        low_words = set(re.findall(r"[a-z]+", text.lower()))
        return not any(fw.lower() in low_words for fw in spec["forb"])
    if t == "word_bounds_only":
        words = re.findall(r"[A-Za-z0-9'-]+", text)
        return bool(spec["lo"] <= len(words) <= spec["hi"])
    if t == "ends_with":
        return text.endswith(spec["closer"])
    if t == "no_commas_anywhere":
        return "," not in text
    if t == "exact_sentences_only":
        if any(re.match(r"^\s*(?:#|-|\*|\d+\.)\s", ln) for ln in text.splitlines()):
            return False
        cleaned = re.sub(r"\d+\.\d+", "NUM", text)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
        return len(sents) == spec["n_sent"] and all(s[-1] in ".!?" for s in sents)
    if t == "strict_json_vals":
        if "```" in text:
            return False
        try:
            obj = json.loads(text)
        except Exception:
            return False
        if not isinstance(obj, dict) or set(obj.keys()) != set(spec["keys"]):
            return False
        for v in obj.values():
            if not isinstance(v, str):
                return False
            if spec.get("no_commas") and "," in v:
                return False
            w = re.findall(r"[A-Za-z0-9'-]+", v)
            if not (spec["min_w"] <= len(w) <= spec["max_w"]):
                return False
        return True
    if t == "caps_numbered_closer":
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        k = spec["k"]
        if len(lines) != k + 2:
            return False
        hdr = lines[0]
        if not re.fullmatch(r"[A-Z][A-Z0-9\s\-:]{3,80}", hdr) or len(hdr.split()) < 2 or any(c.islower() for c in hdr):
            return False
        if not all(lines[j + 1].startswith(f"{j + 1}. ") and len(lines[j + 1]) > 5 for j in range(k)):
            return False
        return lines[-1] == spec["closer"]
    return verify_programmatic_if(text, json.dumps(spec)) == 1.0


def verify_programmatic_if(content: str, spec_json: str) -> float:
    """Verify programmatic IF constraints strictly and reject any spurious \\boxed{} leakage."""
    text = (content or "").strip()
    if not text or "\\boxed{" in text:
        return 0.0
    spec = json.loads(spec_json)
    t = spec["type"]
    if t == "multi":
        return 1.0 if all(_verify_single_if_check(text, sub) for sub in spec["checks"]) else 0.0
    if t == "exact_bullets":
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return 1.0 if len(lines) == spec["k"] and all(ln.startswith("- ") and len(ln) > 4 for ln in lines) else 0.0
    if t == "word_bounds_kw":
        words = re.findall(r"[A-Za-z0-9'-]+", text)
        cnt = sum(1 for w in words if w.lower() == spec["kw"].lower())
        return 1.0 if (spec["lo"] <= len(words) <= spec["hi"] and cnt >= spec["min_cnt"]) else 0.0
    if t == "forb_paras":
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if len(paras) != spec["n_para"]:
            return 0.0
        if any(re.match(r"^(?:#|-|\*|\d+\.)\s", p) for p in paras):
            return 0.0
        low_words = set(re.findall(r"[a-z]+", text.lower()))
        return 0.0 if any(fw.lower() in low_words for fw in spec["forb"]) else 1.0
    if t == "strict_json":
        if "```" in text:
            return 0.0
        try:
            obj = json.loads(text)
        except Exception:
            return 0.0
        if not isinstance(obj, dict) or set(obj.keys()) != set(spec["keys"]):
            return 0.0
        return 1.0 if all(isinstance(v, str) and len(v.strip()) >= 3 for v in obj.values()) else 0.0
    if t == "title_closer":
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(lines) < 2 or not re.fullmatch(r"<<[^<>]{3,80}>>", lines[0]):
            return 0.0
        words = re.findall(r"[A-Za-z0-9'-]+", text)
        return 1.0 if (len(words) <= spec["max_words"] and text.endswith(spec["closer"])) else 0.0
    if t == "exact_sentences_phrase":
        if any(re.match(r"^\s*(?:#|-|\*|\d+\.)\s", ln) for ln in text.splitlines()):
            return 0.0
        if spec["phrase"] not in text:
            return 0.0
        # Strip decimal numbers like 3.14 before splitting sentence terminators
        cleaned = re.sub(r"\d+\.\d+", "NUM", text)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
        if len(sents) != spec["n_sent"]:
            return 0.0
        return 1.0 if all(s[-1] in ".!?" for s in sents) else 0.0
    if t == "caps_header_numbered":
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        k = spec["k"]
        if len(lines) != k + 1:
            return 0.0
        hdr = lines[0]
        if not re.fullmatch(r"[A-Z][A-Z0-9\s\-:]{3,80}", hdr) or len(hdr.split()) < 2 or any(c.islower() for c in hdr):
            return 0.0
        return 1.0 if all(lines[j + 1].startswith(f"{j + 1}. ") and len(lines[j + 1]) > 5 for j in range(k)) else 0.0
    if t == "no_comma_star_bullets":
        if "," in text:
            return 0.0
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return 1.0 if len(lines) == spec["k"] and all(ln.startswith("* ") and len(ln) > 4 for ln in lines) else 0.0
    if t == "two_h2_sections":
        h2s = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("## ")]
        if h2s != [f"## {spec['h1']}", f"## {spec['h2']}"]:
            return 0.0
        words = re.findall(r"[A-Za-z0-9'-]+", text)
        if len(words) < spec["min_words"]:
            return 0.0
        p1 = text.split(f"## {spec['h1']}", 1)[1].split(f"## {spec['h2']}", 1)[0].strip()
        p2 = text.split(f"## {spec['h2']}", 1)[1].strip()
        return 1.0 if (len(p1) >= 20 and len(p2) >= 20) else 0.0
    if t == "opener_closer_maxw":
        words = re.findall(r"[A-Za-z0-9'-]+", text)
        ok = (
            text.startswith(spec["opener"]) and text.endswith(spec["closer"]) and 10 <= len(words) <= spec["max_words"]
        )
        return 1.0 if ok else 0.0
    return 0.0


def verify_rlvr_completion(item: dict[str, Any], reasoning: str, content: str) -> float:
    """Strict on-policy RLVR verifier: requires non-empty closed to=user content across all domains."""
    _ = reasoning
    if not (content or "").strip():
        return 0.0
    v = item["verifier"]
    if v == "python_exec":
        code = extract_python_code(content)
        if not code:
            return 0.0
        script = code + "\n\n" + "\n".join(item["tests"]) + "\n"
        return 1.0 if run_python_script(script, timeout_sec=3.0) else 0.0
    if v == "if_constraints":
        return verify_programmatic_if(content, item["answer"])
    if v == "mcq_letter":
        pred_let = extract_mcq_letter(content, "")
        return 1.0 if pred_let == str(item["answer"]).strip().upper() else 0.0
    pred = extract_boxed(content)
    if pred is None:
        return 0.0
    if v == "exact_output":
        cleaned = re.sub(r"\\(?:text|mathrm|mathbf|textbf)\{([^}]*)\}", r"\1", pred).strip().strip("$")

        def _norm_ws(s: str) -> str:
            return re.sub(r"\s+", " ", (s or "").strip().lower())

        if _norm_ws(cleaned) == _norm_ws(item["answer"]):
            return 1.0
        if "," not in item["answer"] and _norm_ws(cleaned.replace(",", " ")) == _norm_ws(item["answer"]):
            return 1.0
        return 1.0 if math_equal(cleaned, item["answer"], rel_tol=1e-3) else 0.0
    rel_tol = 0.02 if "physics_brawl" in str(item.get("domain", "")) else 1e-6
    return 1.0 if math_equal(pred, item["answer"], rel_tol=rel_tol) else 0.0


def _format_mcq_prompt(question: str, choices: list[str], *, effort_hint: str = "concisely") -> str:
    letters = "ABCDEFGHIJ"
    opts = "\n".join(f"{letters[k]}. {opt}" for k, opt in enumerate(choices[:10]))
    return (
        f"Answer the following multiple-choice question. Reason {effort_hint}, then put ONLY the single "
        f"capital letter of the correct option inside \\boxed{{}}.\n\n"
        f"Question: {question.strip()}\n\nOptions:\n{opts}"
    )


def build_v5_prompt_pool(
    *,
    crawled_jsonl: Path,
    output_dir: Path,
    n_shards: int = 4,
    seed: int = 2026,
) -> dict[str, Any]:
    """Build 1,600 zero-contamination prompts across 6 domains and both low/medium reasoning effort."""
    if load_dataset is None:
        raise RuntimeError("datasets package is required to build the v5 RLVR prompt pool.")
    output_dir.mkdir(parents=True, exist_ok=True)
    auditor = ContaminationAuditor.from_sealed_benchmarks()
    seen: set[str] = set()
    blocked = 0
    prompts: list[dict[str, Any]] = []

    def _add(item: dict[str, Any], raw_prob: str) -> bool:
        nonlocal blocked
        p = raw_prob.strip()
        if len(p) < 25 or len(p) > 2800:
            return False
        h_raw = hashlib.sha256(re.sub(r"\s+", " ", p.lower()).encode()).hexdigest()
        h_up = hashlib.sha256(re.sub(r"\s+", " ", item["user_prompt"].lower()).encode()).hexdigest()
        if h_raw in seen or h_up in seen:
            return False
        if auditor.check_text(p, gram5_threshold=0.40)["contaminated"]:
            blocked += 1
            return False
        if auditor.check_text(item["user_prompt"], gram5_threshold=0.40)["contaminated"]:
            blocked += 1
            return False
        seen.add(h_raw)
        seen.add(h_up)
        prompts.append(item)
        return True

    # 1. Firecrawl+Tavily frontier science corpus: 120 concise Euler (low) + 100 FYKOS Physics Brawl (medium)
    c_euler = c_phys = 0
    if crawled_jsonl.exists():
        with crawled_jsonl.open("r", encoding="utf-8") as fh:
            all_c = [json.loads(ln) for ln in fh if ln.strip()]
        euler_c = [r for r in all_c if r.get("domain") == "math_algo_euler"]
        # Prioritize shorter/earlier Euler problems so base Muse-Glimmer has genuine mixed pass rates
        euler_c.sort(key=lambda r: len(str(r.get("problem") or "")))
        for rec in euler_c:
            if c_euler >= 120:
                break
            prob = strip_markdown_noise(str(rec.get("problem") or ""))
            ans = str(rec.get("answer") or "").strip()
            if not ans or len(ans) > 48:
                continue
            up = (
                "Solve the following mathematical problem step by step. Put ONLY your final answer inside \\boxed{}.\n\n"
                + prob
            )
            if _add(
                {
                    "domain": "firecrawl_euler_low",
                    "verifier": "math_symbolic",
                    "effort": "low",
                    "user_prompt": up,
                    "answer": ans,
                },
                prob,
            ):
                c_euler += 1

        phys_c = [r for r in all_c if "physics" in str(r.get("domain") or "")]
        random.Random(seed).shuffle(phys_c)
        for rec in phys_c:
            if c_phys >= 100:
                break
            prob = strip_markdown_noise(str(rec.get("problem") or ""))
            ans = str(rec.get("answer") or "").strip()
            if not ans or len(ans) > 48:
                continue
            up = (
                "Solve the following physics problem step by step. Put ONLY your final numerical answer inside \\boxed{}.\n\n"
                + prob
            )
            if _add(
                {
                    "domain": "firecrawl_physics_brawl_med",
                    "verifier": "math_symbolic",
                    "effort": "medium",
                    "user_prompt": up,
                    "answer": ans,
                },
                prob,
            ):
                c_phys += 1

    # 2. OpenR1-Math-220k (180 concise low + 100 harder medium)
    m_low = m_med = 0
    for rec in load_dataset("open-r1/OpenR1-Math-220k", "default", split="train", streaming=True):
        if m_low >= 180 and m_med >= 100:
            break
        prob = str(rec.get("problem") or "").strip()
        ans = str(rec.get("answer") or "").strip()
        if not ans or len(ans) > 48:
            continue
        up = "Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\n" + prob
        if (
            len(prob) <= 450
            and m_low < 180
            and _add(
                {
                    "domain": "openr1_math_low",
                    "verifier": "math_symbolic",
                    "effort": "low",
                    "user_prompt": up,
                    "answer": ans,
                },
                prob,
            )
        ):
            m_low += 1
        elif m_med < 100 and _add(
            {
                "domain": "openr1_math_med",
                "verifier": "math_symbolic",
                "effort": "medium",
                "user_prompt": up,
                "answer": ans,
            },
            prob,
        ):
            m_med += 1

    # 3. OpenMathReasoning (120 medium competition math, explicitly excluding AIME 2024/2025)
    omr_cnt = 0
    for rec in load_dataset("nvidia/OpenMathReasoning", split="cot", streaming=True):
        if omr_cnt >= 120:
            break
        psrc = str(rec.get("problem_source") or "").lower()
        if any(tag in psrc for tag in ("aime_2024", "aime_2025", "aime24", "aime25")):
            continue
        prob = str(rec.get("problem") or "").strip()
        ans = str(rec.get("expected_answer") or "").strip()
        if not ans or len(ans) > 48:
            continue
        up = "Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\n" + prob
        if _add(
            {
                "domain": "omr_math_med",
                "verifier": "math_symbolic",
                "effort": "medium",
                "user_prompt": up,
                "answer": ans,
            },
            prob,
        ):
            omr_cnt += 1

    # 4. PhD Science MCQ & Quantitative (nvidia/OpenScienceReasoning-2, 360 medium matching GPQA effort!)
    sci_mcq = sci_num = 0
    for rec in load_dataset("nvidia/OpenScienceReasoning-2", split="train", streaming=True):
        if sci_mcq >= 240 and sci_num >= 120:
            break
        q = str(rec.get("input") or "").strip()
        ans = str(rec.get("expected_answer") or "").strip()
        if not ans or len(ans) > 32:
            continue
        is_mcq = bool(re.fullmatch(r"[A-J]", ans.upper()))
        if is_mcq and sci_mcq < 240:
            up = (
                q
                if "\\boxed" in q
                else (
                    q + "\n\nReason carefully step by step, then put ONLY the single capital letter inside \\boxed{}."
                )
            )
            if _add(
                {
                    "domain": "osr2_science_mcq_med",
                    "verifier": "mcq_letter",
                    "effort": "medium",
                    "user_prompt": up,
                    "answer": ans.upper(),
                },
                q,
            ):
                sci_mcq += 1
        elif not is_mcq and sci_num < 120:
            up = q if "\\boxed" in q else (q + "\n\nPut ONLY your final answer inside \\boxed{}.")
            if _add(
                {
                    "domain": "osr2_science_num_med",
                    "verifier": "math_symbolic",
                    "effort": "medium",
                    "user_prompt": up,
                    "answer": ans,
                },
                q,
            ):
                sci_num += 1

    # 5. Verified Python Code Execution (160 AceCode-87K + 80 MBPP full train/validation = 240 low!)
    ace_cnt = 0
    for rec in load_dataset("TIGER-Lab/AceCode-87K", split="train", streaming=True):
        if ace_cnt >= 160:
            break
        q = str(rec.get("question") or "").strip()
        tests = [str(t).strip() for t in (rec.get("test_cases") or []) if str(t).strip().startswith("assert ")]
        if len(tests) < 2 or len(tests) > 12:
            continue
        up = (
            "Write a clean, self-contained Python solution for the following task. "
            "Put your complete Python code inside a single ```python ... ``` code block.\n\n"
            f"{q}\n\nExample test:\n{tests[0]}"
        )
        if _add(
            {
                "domain": "code_ace_low",
                "verifier": "python_exec",
                "effort": "low",
                "user_prompt": up,
                "answer": "",
                "tests": tests,
            },
            q,
        ):
            ace_cnt += 1

    mbpp_cnt = 0
    for sp_name in ("train", "validation"):
        for rec in load_dataset("google-research-datasets/mbpp", "full", split=sp_name):
            if mbpp_cnt >= 80:
                break
            prob = str(rec.get("text") or "").strip()
            tests = [str(t).strip() for t in (rec.get("test_list") or []) if str(t).strip()]
            setup = str(rec.get("test_setup_code") or "").strip()
            if not tests:
                continue
            full_tests = ([setup] if setup else []) + tests
            up = (
                "Write a clean, self-contained Python solution for the following task. "
                "Put your complete Python code inside a single ```python ... ``` code block.\n\n"
                f"Task: {prob}\nExample test: {tests[0]}"
            )
            if _add(
                {
                    "domain": "code_mbpp_low",
                    "verifier": "python_exec",
                    "effort": "low",
                    "user_prompt": up,
                    "answer": "",
                    "tests": full_tests,
                },
                prob,
            ):
                mbpp_cnt += 1

    # 6. General & Non-STEM Reasoning MCQ (90 cais/mmlu auxiliary_train + 50 CommonsenseQA + 40 ARC-Challenge = 180 low!)
    mmlu_cnt = 0
    for rec in load_dataset("cais/mmlu", "auxiliary_train", split="train", streaming=True):
        if mmlu_cnt >= 90:
            break
        inner = rec.get("train") if isinstance(rec.get("train"), dict) else rec
        q = str(inner.get("question") or "").strip()
        choices = [str(c) for c in (inner.get("choices") or [])]
        ans_idx = inner.get("answer")
        if not choices or not isinstance(ans_idx, int) or not (0 <= ans_idx < len(choices)):
            continue
        ans_let = "ABCDEFGHIJ"[ans_idx]
        up = _format_mcq_prompt(q, choices)
        if _add(
            {
                "domain": "nonstem_mmlu_aux_low",
                "verifier": "mcq_letter",
                "effort": "low",
                "user_prompt": up,
                "answer": ans_let,
            },
            q,
        ):
            mmlu_cnt += 1

    csqa_cnt = 0
    for rec in load_dataset("tau/commonsense_qa", split="train"):
        if csqa_cnt >= 50:
            break
        q = str(rec.get("question") or "").strip()
        ch = rec.get("choices") or {}
        labels, texts = list(ch.get("label") or []), list(ch.get("text") or [])
        ak = str(rec.get("answerKey") or "").strip()
        if ak not in labels or len(labels) != len(texts):
            continue
        ans_let = "ABCDEFGHIJ"[labels.index(ak)]
        up = _format_mcq_prompt(q, texts)
        if _add(
            {
                "domain": "nonstem_csqa_low",
                "verifier": "mcq_letter",
                "effort": "low",
                "user_prompt": up,
                "answer": ans_let,
            },
            q,
        ):
            csqa_cnt += 1

    arc_cnt = 0
    for rec in load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train"):
        if arc_cnt >= 40:
            break
        q = str(rec.get("question") or "").strip()
        ch = rec.get("choices") or {}
        labels, texts = list(ch.get("label") or []), list(ch.get("text") or [])
        ak = str(rec.get("answerKey") or "").strip()
        if ak not in labels or len(labels) != len(texts):
            continue
        ans_let = "ABCDEFGHIJ"[labels.index(ak)]
        up = _format_mcq_prompt(q, texts)
        if _add(
            {
                "domain": "science_arc_low",
                "verifier": "mcq_letter",
                "effort": "low",
                "user_prompt": up,
                "answer": ans_let,
            },
            q,
        ):
            arc_cnt += 1

    # 7. Programmatic Instruction-Following Constraints (200 low, 10 distinct verifiable types, zero \boxed{}!)
    for item in generate_programmatic_if_prompts(200, seed=seed):
        _add(item, item["user_prompt"])

    random.Random(seed).shuffle(prompts)
    pool_path = output_dir / "v5_prompts_1600.jsonl"
    pool_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in prompts) + "\n", encoding="utf-8")
    for s in range(n_shards):
        shard_rows = prompts[s::n_shards]
        (output_dir / f"shard_{s}_prompts.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in shard_rows) + "\n", encoding="utf-8"
        )
    summary = {
        "pool_path": str(pool_path),
        "n_prompts": len(prompts),
        "blocked_contaminated": blocked,
        "n_shards": n_shards,
        "by_domain": dict(Counter(x["domain"] for x in prompts)),
        "by_effort": dict(Counter(x["effort"] for x in prompts)),
    }
    (output_dir / "v5_prompt_pool_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_v6_delta_prompt_pool(
    *,
    exclude_prompt_files: list[Path],
    output_dir: Path,
    n_shards: int = 4,
    seed: int = 2027,
) -> dict[str, Any]:
    """Build 1,500 fresh zero-contamination prompts disjoint from v5 and all 13,822 sealed eval rows."""
    if load_dataset is None:
        raise RuntimeError("datasets package is required to build the v6 RLVR prompt pool.")
    output_dir.mkdir(parents=True, exist_ok=True)
    auditor = ContaminationAuditor.from_sealed_benchmarks()
    seen: set[str] = set()
    for pfile in exclude_prompt_files:
        if not pfile.exists():
            continue
        with pfile.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                up = str(r.get("user_prompt") or "")
                if not up and isinstance(r.get("prompt"), list) and r["prompt"]:
                    up = str(r["prompt"][0].get("content") or "")
                if up:
                    seen.add(hashlib.sha256(re.sub(r"\s+", " ", up.lower()).encode()).hexdigest())
                    if "\n\n" in up:
                        tail = up.split("\n\n", 1)[1]
                        seen.add(hashlib.sha256(re.sub(r"\s+", " ", tail.lower()).encode()).hexdigest())

    blocked = 0
    prompts: list[dict[str, Any]] = []

    def _add(item: dict[str, Any], raw_prob: str) -> bool:
        nonlocal blocked
        p = raw_prob.strip()
        if len(p) < 25 or len(p) > 2800:
            return False
        h_raw = hashlib.sha256(re.sub(r"\s+", " ", p.lower()).encode()).hexdigest()
        h_up = hashlib.sha256(re.sub(r"\s+", " ", item["user_prompt"].lower()).encode()).hexdigest()
        if h_raw in seen or h_up in seen:
            return False
        if auditor.check_text(p, gram5_threshold=0.40)["contaminated"]:
            blocked += 1
            return False
        if auditor.check_text(item["user_prompt"], gram5_threshold=0.40)["contaminated"]:
            blocked += 1
            return False
        seen.add(h_raw)
        seen.add(h_up)
        prompts.append(item)
        return True

    # 1. Harder 2-3 constraint programmatic IF prompts (350 low)
    for item in generate_multiconstraint_if_prompts(350, seed=seed):
        _add(item, item["user_prompt"])

    # 2. Fresh unseen AceCode-87K Python execution (300 low; half function-completion style matching HumanEval!)
    ace_cnt = 0
    for rec in load_dataset("TIGER-Lab/AceCode-87K", split="train", streaming=True):
        if ace_cnt >= 300:
            break
        q = str(rec.get("question") or "").strip()
        tests = [str(t).strip() for t in (rec.get("test_cases") or []) if str(t).strip().startswith("assert ")]
        if len(tests) < 2 or len(tests) > 12:
            continue
        if ace_cnt % 2 == 0 and "def " in q:
            up = (
                "Complete the following Python function cleanly and accurately. "
                "Return the complete function implementation inside a single ```python ... ``` code block.\n\n"
                f"{q}\n\nExample test:\n{tests[0]}"
            )
        else:
            up = (
                "Write a clean, self-contained Python solution for the following task. "
                "Put your complete Python code inside a single ```python ... ``` code block.\n\n"
                f"{q}\n\nExample test:\n{tests[0]}"
            )
        if _add(
            {
                "domain": "code_ace_v6_low",
                "verifier": "python_exec",
                "effort": "low",
                "user_prompt": up,
                "answer": "",
                "tests": tests,
            },
            q,
        ):
            ace_cnt += 1

    # 3. Fresh unseen nvidia/OpenScienceReasoning-2 PhD Science MCQ/Num (400 medium — targets GPQA closure & accuracy!)
    sci_mcq = sci_num = 0
    for rec in load_dataset("nvidia/OpenScienceReasoning-2", split="train", streaming=True):
        if sci_mcq >= 280 and sci_num >= 120:
            break
        q = str(rec.get("input") or "").strip()
        ans = str(rec.get("expected_answer") or "").strip()
        if not ans or len(ans) > 32:
            continue
        is_mcq = bool(re.fullmatch(r"[A-J]", ans.upper()))
        if is_mcq and sci_mcq < 280:
            up = (
                q
                if "\\boxed" in q
                else (
                    q + "\n\nReason carefully step by step, then put ONLY the single capital letter inside \\boxed{}."
                )
            )
            if _add(
                {
                    "domain": "osr2_science_mcq_med",
                    "verifier": "mcq_letter",
                    "effort": "medium",
                    "user_prompt": up,
                    "answer": ans.upper(),
                },
                q,
            ):
                sci_mcq += 1
        elif not is_mcq and sci_num < 120:
            up = q if "\\boxed" in q else (q + "\n\nPut ONLY your final answer inside \\boxed{}.")
            if _add(
                {
                    "domain": "osr2_science_num_med",
                    "verifier": "math_symbolic",
                    "effort": "medium",
                    "user_prompt": up,
                    "answer": ans,
                },
                q,
            ):
                sci_num += 1

    # 4. Fresh unseen OpenR1-Math (150 low + 50 medium) + OpenMathReasoning (50 medium, excluding AIME 24/25)
    m_low = m_med = 0
    for rec in load_dataset("open-r1/OpenR1-Math-220k", "default", split="train", streaming=True):
        if m_low >= 150 and m_med >= 50:
            break
        prob = str(rec.get("problem") or "").strip()
        ans = str(rec.get("answer") or "").strip()
        if not ans or len(ans) > 48:
            continue
        up = "Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\n" + prob
        if (
            len(prob) <= 450
            and m_low < 150
            and _add(
                {
                    "domain": "openr1_math_low",
                    "verifier": "math_symbolic",
                    "effort": "low",
                    "user_prompt": up,
                    "answer": ans,
                },
                prob,
            )
        ):
            m_low += 1
        elif m_med < 50 and _add(
            {
                "domain": "openr1_math_med",
                "verifier": "math_symbolic",
                "effort": "medium",
                "user_prompt": up,
                "answer": ans,
            },
            prob,
        ):
            m_med += 1

    omr_cnt = 0
    for rec in load_dataset("nvidia/OpenMathReasoning", split="cot", streaming=True):
        if omr_cnt >= 50:
            break
        psrc = str(rec.get("problem_source") or "").lower()
        if any(tag in psrc for tag in ("aime_2024", "aime_2025", "aime24", "aime25")):
            continue
        prob = str(rec.get("problem") or "").strip()
        ans = str(rec.get("expected_answer") or "").strip()
        if not ans or len(ans) > 48:
            continue
        up = "Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\n" + prob
        if _add(
            {
                "domain": "omr_math_med",
                "verifier": "math_symbolic",
                "effort": "medium",
                "user_prompt": up,
                "answer": ans,
            },
            prob,
        ):
            omr_cnt += 1

    # 5. Fresh unseen cais/mmlu auxiliary_train (200 low Non-STEM MCQ — 45.6% mixed yield in v5!)
    mmlu_cnt = 0
    for rec in load_dataset("cais/mmlu", "auxiliary_train", split="train", streaming=True):
        if mmlu_cnt >= 200:
            break
        inner = rec.get("train") if isinstance(rec.get("train"), dict) else rec
        q = str(inner.get("question") or "").strip()
        choices = [str(c) for c in (inner.get("choices") or [])]
        ans_idx = inner.get("answer")
        if not choices or not isinstance(ans_idx, int) or not (0 <= ans_idx < len(choices)):
            continue
        ans_let = "ABCDEFGHIJ"[ans_idx]
        up = _format_mcq_prompt(q, choices)
        if _add(
            {
                "domain": "nonstem_mmlu_aux_low",
                "verifier": "mcq_letter",
                "effort": "low",
                "user_prompt": up,
                "answer": ans_let,
            },
            q,
        ):
            mmlu_cnt += 1

    random.Random(seed).shuffle(prompts)
    pool_path = output_dir / "v6_delta_prompts_1500.jsonl"
    pool_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in prompts) + "\n", encoding="utf-8")
    for s in range(n_shards):
        shard_rows = prompts[s::n_shards]
        (output_dir / f"shard_{s}_prompts.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in shard_rows) + "\n", encoding="utf-8"
        )
    summary = {
        "pool_path": str(pool_path),
        "n_prompts": len(prompts),
        "blocked_contaminated": blocked,
        "n_shards": n_shards,
        "by_domain": dict(Counter(x["domain"] for x in prompts)),
        "by_effort": dict(Counter(x["effort"] for x in prompts)),
    }
    (output_dir / "v6_prompt_pool_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


_WRAPPER_PREFIXES = (
    "solve the following math problem",
    "write a clean, self-contained python",
    "complete the following python function",
)
_WRAPPER_SUFFIXES = (
    "reason carefully step by step",
    "put only your final answer",
    "select the single best answer",
    "put your final answer",
)


def _prompt_dedup_keys(text: str) -> set[str]:
    """Return normalized SHA-256 keys covering full prompt and core question text with known wrappers stripped."""
    keys: set[str] = set()
    stripped = text.strip()
    candidates = [stripped]
    if "\n\n" in stripped:
        head, tail = stripped.split("\n\n", 1)
        if head.strip().lower().startswith(_WRAPPER_PREFIXES):
            core = tail.strip()
            candidates.append(core)
            if "\n\nExample test:" in core:
                candidates.append(core.split("\n\nExample test:", 1)[0].strip())
        before_last, last_para = stripped.rsplit("\n\n", 1)
        if last_para.strip().lower().startswith(_WRAPPER_SUFFIXES):
            candidates.append(before_last.strip())
    if "\n\nExample test:" in stripped:
        candidates.append(stripped.split("\n\nExample test:", 1)[0].strip())
    if "\n\nA. " in stripped:
        candidates.append(stripped.split("\n\nA. ", 1)[0].strip())
    for cand in candidates:
        norm = re.sub(r"\s+", " ", cand.lower()).strip()
        if len(norm) >= 20:
            keys.add(hashlib.sha256(norm.encode()).hexdigest())
    return keys


def build_v7_round2_prompt_pool(
    *,
    exclude_prompt_files: list[Path],
    output_dir: Path,
    n_shards: int = 4,
    seed: int = 2028,
) -> dict[str, Any]:
    """Build 1,800 fresh zero-contamination Round-2 prompts disjoint from v5/v6 and all 13,822 sealed eval rows."""
    if load_dataset is None:
        raise RuntimeError("datasets package is required to build the v7 Round-2 RLVR prompt pool.")
    output_dir.mkdir(parents=True, exist_ok=True)
    auditor = ContaminationAuditor.from_sealed_benchmarks()
    seen: set[str] = set()
    for pfile in exclude_prompt_files:
        if not pfile.exists():
            continue
        with pfile.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                up = str(r.get("user_prompt") or "")
                if not up and isinstance(r.get("prompt"), list) and r["prompt"]:
                    up = str(r["prompt"][0].get("content") or "")
                if up:
                    seen.update(_prompt_dedup_keys(up))

    blocked = 0
    prompts: list[dict[str, Any]] = []

    def _add(item: dict[str, Any], raw_prob: str) -> bool:
        nonlocal blocked
        p = raw_prob.strip()
        if len(p) < 25 or len(p) > 2800:
            return False
        item_keys = _prompt_dedup_keys(p) | _prompt_dedup_keys(item["user_prompt"])
        if item_keys & seen:
            return False
        if auditor.check_text(p, gram5_threshold=0.40)["contaminated"]:
            blocked += 1
            return False
        if auditor.check_text(item["user_prompt"], gram5_threshold=0.40)["contaminated"]:
            blocked += 1
            return False
        seen.update(item_keys)
        prompts.append(item)
        return True

    # 1. Fresh multi-constraint IF prompts (350 low, fresh seed 2028)
    for item in generate_multiconstraint_if_prompts(350, seed=seed):
        item["domain"] = "rlvr_if_multi_r2_low"
        _add(item, item["user_prompt"])

    # 2. Fresh unseen AceCode-87K Python execution (350 low; half function-completion style matching HumanEval)
    ace_cnt = 0
    for rec in load_dataset("TIGER-Lab/AceCode-87K", split="train", streaming=True):
        if ace_cnt >= 350:
            break
        q = str(rec.get("question") or "").strip()
        tests = [str(t).strip() for t in (rec.get("test_cases") or []) if str(t).strip().startswith("assert ")]
        if len(tests) < 2 or len(tests) > 12:
            continue
        if ace_cnt % 2 == 0 and "def " in q:
            up = (
                "Complete the following Python function cleanly and accurately. "
                "Return the complete function implementation inside a single ```python ... ``` code block.\n\n"
                f"{q}\n\nExample test:\n{tests[0]}"
            )
        else:
            up = (
                "Write a clean, self-contained Python solution for the following task. "
                "Put your complete Python code inside a single ```python ... ``` code block.\n\n"
                f"{q}\n\nExample test:\n{tests[0]}"
            )
        if _add(
            {
                "domain": "code_ace_r2_low",
                "verifier": "python_exec",
                "effort": "low",
                "user_prompt": up,
                "answer": "",
                "tests": tests,
            },
            q,
        ):
            ace_cnt += 1

    # 3. Harder, longer PhD Science MCQ/Num from nvidia/OpenScienceReasoning-2 (500 medium — targets GPQA!)
    sci_mcq = sci_num = 0
    for rec in load_dataset("nvidia/OpenScienceReasoning-2", split="train", streaming=True):
        if sci_mcq >= 360 and sci_num >= 140:
            break
        q = str(rec.get("input") or "").strip()
        ans = str(rec.get("expected_answer") or "").strip()
        if len(q) < 260 or not ans or len(ans) > 32:
            continue
        is_mcq = bool(re.fullmatch(r"[A-J]", ans.upper()))
        if is_mcq and sci_mcq < 360:
            up = (
                q
                if "\\boxed" in q
                else (
                    q + "\n\nReason carefully step by step, then put ONLY the single capital letter inside \\boxed{}."
                )
            )
            if _add(
                {
                    "domain": "osr2_science_mcq_r2_med",
                    "verifier": "mcq_letter",
                    "effort": "medium",
                    "user_prompt": up,
                    "answer": ans.upper(),
                },
                q,
            ):
                sci_mcq += 1
        elif not is_mcq and sci_num < 140:
            up = q if "\\boxed" in q else (q + "\n\nPut ONLY your final answer inside \\boxed{}.")
            if _add(
                {
                    "domain": "osr2_science_num_r2_med",
                    "verifier": "math_symbolic",
                    "effort": "medium",
                    "user_prompt": up,
                    "answer": ans,
                },
                q,
            ):
                sci_num += 1

    # 4. Fresh unseen OpenR1-Math (180 low + 90 medium) + OpenMathReasoning (80 medium, excluding AIME 24/25)
    m_low = m_med = 0
    for rec in load_dataset("open-r1/OpenR1-Math-220k", "default", split="train", streaming=True):
        if m_low >= 180 and m_med >= 90:
            break
        prob = str(rec.get("problem") or "").strip()
        ans = str(rec.get("answer") or "").strip()
        if not ans or len(ans) > 48:
            continue
        up = "Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\n" + prob
        if (
            len(prob) <= 450
            and m_low < 180
            and _add(
                {
                    "domain": "openr1_math_r2_low",
                    "verifier": "math_symbolic",
                    "effort": "low",
                    "user_prompt": up,
                    "answer": ans,
                },
                prob,
            )
        ):
            m_low += 1
        elif m_med < 90 and _add(
            {
                "domain": "openr1_math_r2_med",
                "verifier": "math_symbolic",
                "effort": "medium",
                "user_prompt": up,
                "answer": ans,
            },
            prob,
        ):
            m_med += 1

    omr_cnt = 0
    for rec in load_dataset("nvidia/OpenMathReasoning", split="cot", streaming=True):
        if omr_cnt >= 80:
            break
        psrc = str(rec.get("problem_source") or "").lower()
        if any(tag in psrc for tag in ("aime_2024", "aime_2025", "aime24", "aime25")):
            continue
        prob = str(rec.get("problem") or "").strip()
        ans = str(rec.get("expected_answer") or "").strip()
        if not ans or len(ans) > 48:
            continue
        up = "Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\n" + prob
        if _add(
            {
                "domain": "omr_math_r2_med",
                "verifier": "math_symbolic",
                "effort": "medium",
                "user_prompt": up,
                "answer": ans,
            },
            prob,
        ):
            omr_cnt += 1

    # 5. Fresh unseen cais/mmlu auxiliary_train (250 low Non-STEM MCQ)
    mmlu_cnt = 0
    for rec in load_dataset("cais/mmlu", "auxiliary_train", split="train", streaming=True):
        if mmlu_cnt >= 250:
            break
        inner = rec.get("train") if isinstance(rec.get("train"), dict) else rec
        q = str(inner.get("question") or "").strip()
        choices = [str(c) for c in (inner.get("choices") or [])]
        ans_idx = inner.get("answer")
        if not choices or not isinstance(ans_idx, int) or not (0 <= ans_idx < len(choices)):
            continue
        ans_let = "ABCDEFGHIJ"[ans_idx]
        up = _format_mcq_prompt(q, choices)
        if _add(
            {
                "domain": "nonstem_mmlu_aux_r2_low",
                "verifier": "mcq_letter",
                "effort": "low",
                "user_prompt": up,
                "answer": ans_let,
            },
            q,
        ):
            mmlu_cnt += 1

    random.Random(seed).shuffle(prompts)
    pool_path = output_dir / "v7_r2_prompts_1800.jsonl"
    pool_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in prompts) + "\n", encoding="utf-8")
    for s in range(n_shards):
        shard_rows = prompts[s::n_shards]
        (output_dir / f"shard_{s}_prompts.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in shard_rows) + "\n", encoding="utf-8"
        )
    summary = {
        "pool_path": str(pool_path),
        "n_prompts": len(prompts),
        "blocked_contaminated": blocked,
        "n_shards": n_shards,
        "by_domain": dict(Counter(x["domain"] for x in prompts)),
        "by_effort": dict(Counter(x["effort"] for x in prompts)),
    }
    (output_dir / "v7_prompt_pool_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Build zero-contamination v5/v6/v7 RLVR prompt pools for Muse-Glimmer-30B."
    )
    p.add_argument("--pool", choices=("v5", "v6", "v7"), default="v5")
    p.add_argument("--crawled_jsonl", default="frontier_science_1528_clean.jsonl")
    p.add_argument("--exclude_jsonl", nargs="*", default=[])
    p.add_argument("--output_dir", default="rlvr_prompts_out")
    p.add_argument("--n_shards", type=int, default=4)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args(argv)
    if args.pool == "v5":
        summary = build_v5_prompt_pool(
            crawled_jsonl=Path(args.crawled_jsonl),
            output_dir=Path(args.output_dir),
            n_shards=args.n_shards,
            seed=args.seed,
        )
    elif args.pool == "v6":
        if not args.exclude_jsonl:
            raise ValueError("--pool v6 requires --exclude_jsonl pointing to the v5 prompt JSONL.")
        summary = build_v6_delta_prompt_pool(
            existing_v5_prompts=Path(args.exclude_jsonl[0]),
            output_dir=Path(args.output_dir),
            n_shards=args.n_shards,
            seed=args.seed,
        )
    else:
        summary = build_v7_round2_prompt_pool(
            exclude_prompt_files=[Path(x) for x in args.exclude_jsonl],
            output_dir=Path(args.output_dir),
            n_shards=args.n_shards,
            seed=args.seed,
        )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
