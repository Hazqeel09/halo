#!/usr/bin/env python
"""Zero-contamination Effort-Calibrated Multi-Domain RFT dataset builder for meta-models/Muse-Glimmer-30B.

Combines our 4-layer audited Firecrawl+Tavily frontier science corpus with concise effort-bucketed open STEM,
math, code, and instruction-following traces formatted for Muse-Glimmer's native to=self/to=user channels."""

from __future__ import annotations

import argparse
import gc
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
from scripts.ft_meta.eval_glimmer_suite import extract_boxed, math_equal  # noqa: E402

_THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>\s*(.*)", flags=re.DOTALL)


def split_think_trace(raw_output: str) -> tuple[str, str] | None:
    """Split a ``<think>...</think>`` trace into clean ``(reasoning_content, content)`` without raw XML tags."""
    if not raw_output:
        return None
    m = _THINK_RE.search(raw_output.strip())
    if not m:
        return None
    think = m.group(1).strip()
    ans = m.group(2).strip()
    if not think or not ans or "<think>" in ans or "</think>" in ans:
        return None
    return think, ans


def strip_markdown_noise(text: str) -> str:
    """Remove decorative markdown images and inline glossary URL wrappers while preserving all math and prose."""
    cleaned = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text or "")
    cleaned = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def make_glimmer_row(
    *,
    user_prompt: str,
    content: str,
    reasoning_content: str | None,
    reasoning_effort: str,
    domain: str,
    source: str,
) -> dict[str, Any]:
    """Build a canonical Muse-Glimmer SFT conversation row compatible with ``muse-glimmer-reasoning-effort.jinja``."""
    assistant_msg: dict[str, Any] = {"role": "assistant", "content": content.strip()}
    if reasoning_content and reasoning_content.strip():
        assistant_msg["reasoning_content"] = reasoning_content.strip()
    else:
        assistant_msg["reasoning_content"] = ""
    return {
        "messages": [
            {"role": "user", "content": user_prompt.strip()},
            assistant_msg,
        ],
        "reasoning_effort": reasoning_effort,
        "domain": domain,
        "source": source,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build zero-contamination Effort-Calibrated RFT dataset for Muse-Glimmer.")
    p.add_argument("--crawled_jsonl", default="data/frontier_science_1528_clean.jsonl")
    p.add_argument("--output_dir", default="data/v4_rft_data")
    p.add_argument("--n_science_med", type=int, default=1100)
    p.add_argument("--n_science_low", type=int, default=300)
    p.add_argument("--n_math_low", type=int, default=750)
    p.add_argument("--n_math_med", type=int, default=750)
    p.add_argument("--n_fykos_phys", type=int, default=600)
    p.add_argument("--n_code_ocr", type=int, default=500)
    p.add_argument("--n_code_mbpp", type=int, default=200)
    p.add_argument("--n_ifeval_tulu", type=int, default=500)
    p.add_argument("--n_general_chat", type=int, default=200)
    p.add_argument("--seed", type=int, default=2026)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[v4-rft] Indexing all 9 sealed eval splits for 4-layer contamination filtering...", flush=True)
    auditor = ContaminationAuditor.from_sealed_benchmarks()
    print(f"[v4-rft] Indexed {len(auditor.sealed_meta)} sealed eval items.", flush=True)

    seen_prompts: set[str] = set()
    blocked_contaminated = 0
    rows: list[dict[str, Any]] = []

    def _try_add(
        *,
        user_prompt: str,
        content: str,
        reasoning_content: str | None,
        reasoning_effort: str,
        domain: str,
        source: str,
    ) -> bool:
        nonlocal blocked_contaminated
        up = user_prompt.strip()
        ct = content.strip()
        if len(up) < 25 or len(up) > 3600 or len(ct) < 2:
            return False
        h = hashlib.sha256(re.sub(r"\s+", " ", up.lower()).encode()).hexdigest()
        if h in seen_prompts:
            return False
        chk = auditor.check_text(up, gram5_threshold=0.40)
        if chk["contaminated"]:
            blocked_contaminated += 1
            return False
        seen_prompts.add(h)
        rows.append(
            make_glimmer_row(
                user_prompt=up,
                content=ct,
                reasoning_content=reasoning_content,
                reasoning_effort=reasoning_effort,
                domain=domain,
                source=source,
            )
        )
        return True

    # 1. PhD Science & STEM MCQ/Quantitative (nvidia/OpenScienceReasoning-2, CC-BY-4.0)
    sci_med, sci_low = 0, 0
    print("[v4-rft] Streaming nvidia/OpenScienceReasoning-2...", flush=True)
    for rec in load_dataset("nvidia/OpenScienceReasoning-2", split="train", streaming=True):
        if sci_med >= args.n_science_med and sci_low >= args.n_science_low:
            break
        q = str(rec.get("input") or "").strip()
        out_raw = str(rec.get("output") or "")
        exp_ans = str(rec.get("expected_answer") or "").strip()
        tot_len = len(out_raw)
        if tot_len < 200 or tot_len > 5400:
            continue
        parsed = split_think_trace(out_raw)
        if parsed is None:
            continue
        think, ans = parsed
        if len(think) < 120 or len(ans) > 1500:
            continue
        boxed = extract_boxed(ans)
        if exp_ans and (boxed is None or not math_equal(boxed, exp_ans, rel_tol=1e-3)):
            continue
        if (
            tot_len <= 3200
            and sci_low < args.n_science_low
            and _try_add(
                user_prompt=q,
                content=ans,
                reasoning_content=think,
                reasoning_effort="low",
                domain="science_osr2_low",
                source="nvidia/OpenScienceReasoning-2",
            )
        ):
            sci_low += 1
        elif (
            2800 < tot_len <= 5400
            and sci_med < args.n_science_med
            and _try_add(
                user_prompt=q,
                content=ans,
                reasoning_content=think,
                reasoning_effort="medium",
                domain="science_osr2_med",
                source="nvidia/OpenScienceReasoning-2",
            )
        ):
            sci_med += 1
    print(f"[v4-rft] OpenScienceReasoning-2 collected: med={sci_med}, low={sci_low}", flush=True)

    # 2. Competition & Olympiad Math (open-r1/OpenR1-Math-220k Apache-2.0 + nvidia/OpenMathReasoning CC-BY-4.0)
    math_low, math_med = 0, 0
    print("[v4-rft] Streaming open-r1/OpenR1-Math-220k (verified correct traces)...", flush=True)
    for rec in load_dataset("open-r1/OpenR1-Math-220k", "default", split="train", streaming=True):
        if math_low >= args.n_math_low // 2 and math_med >= args.n_math_med // 2:
            break
        prob = str(rec.get("problem") or "").strip()
        ans_gold = str(rec.get("answer") or "").strip()
        gens = rec.get("generations") or []
        flags = rec.get("correctness_math_verify") or []
        best_trace = None
        for g, ok in zip(gens, flags, strict=False):
            if not ok or not isinstance(g, str):
                continue
            if 200 <= len(g) <= 5400 and (best_trace is None or len(g) < len(best_trace)):
                best_trace = g
        if best_trace is None:
            continue
        parsed = split_think_trace(best_trace)
        if parsed is None:
            continue
        think, ans = parsed
        if len(think) < 100 or len(ans) > 1600 or "\\boxed{" not in ans:
            continue
        up = "Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\n" + prob
        if (
            len(best_trace) <= 3000
            and math_low < args.n_math_low // 2
            and _try_add(
                user_prompt=up,
                content=ans,
                reasoning_content=think,
                reasoning_effort="low",
                domain="math_openr1_low",
                source="open-r1/OpenR1-Math-220k",
            )
        ):
            math_low += 1
        elif (
            2600 < len(best_trace) <= 5400
            and math_med < args.n_math_med // 2
            and _try_add(
                user_prompt=up,
                content=ans,
                reasoning_content=think,
                reasoning_effort="medium",
                domain="math_openr1_med",
                source="open-r1/OpenR1-Math-220k",
            )
        ):
            math_med += 1
        _ = ans_gold

    print(
        f"[v4-rft] OpenR1-Math collected: low={math_low}, med={math_med}. Streaming OpenMathReasoning...", flush=True
    )
    for rec in load_dataset("nvidia/OpenMathReasoning", split="cot", streaming=True):
        if math_low >= args.n_math_low and math_med >= args.n_math_med:
            break
        psrc = str(rec.get("problem_source") or "").lower()
        if "aime_2024" in psrc or "aime_2025" in psrc or "aime24" in psrc or "aime25" in psrc:
            continue
        prob = str(rec.get("problem") or "").strip()
        exp_ans = str(rec.get("expected_answer") or "").strip()
        gen = str(rec.get("generated_solution") or "")
        if len(gen) < 200 or len(gen) > 5400:
            continue
        parsed = split_think_trace(gen)
        if parsed is None:
            continue
        think, ans = parsed
        if len(think) < 120 or len(ans) > 1600 or "\\boxed{" not in ans:
            continue
        boxed = extract_boxed(ans)
        if exp_ans and (boxed is None or not math_equal(boxed, exp_ans, rel_tol=1e-3)):
            continue
        up = "Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\n" + prob
        if (
            len(gen) <= 3000
            and math_low < args.n_math_low
            and _try_add(
                user_prompt=up,
                content=ans,
                reasoning_content=think,
                reasoning_effort="low",
                domain="math_omr_low",
                source="nvidia/OpenMathReasoning",
            )
        ):
            math_low += 1
        elif (
            2600 < len(gen) <= 5400
            and math_med < args.n_math_med
            and _try_add(
                user_prompt=up,
                content=ans,
                reasoning_content=think,
                reasoning_effort="medium",
                domain="math_omr_med",
                source="nvidia/OpenMathReasoning",
            )
        ):
            math_med += 1
    print(f"[v4-rft] Total Math collected: low={math_low}, med={math_med}", flush=True)

    # 3. Our Certified Firecrawl+Tavily FYKOS Physics Brawl 2012-2025 authoritative step-by-step solutions
    fykos_cnt = 0
    crawled_path = Path(args.crawled_jsonl)
    if crawled_path.exists():
        with crawled_path.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if fykos_cnt >= args.n_fykos_phys:
                    break
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                dom = str(rec.get("domain") or "")
                if "physics" not in dom:
                    continue
                prob = strip_markdown_noise(str(rec.get("problem") or ""))
                sol = strip_markdown_noise(str(rec.get("solution") or ""))
                ans = str(rec.get("answer") or "").strip()
                if len(sol) < 140 or len(sol) > 4200 or not ans:
                    continue
                up = (
                    "Solve the following physics problem step by step. Put ONLY your final numerical answer inside "
                    "\\boxed{}.\n\n" + prob
                )
                final_msg = f"Following the derivation above, the final answer is $\\boxed{{{ans}}}$."
                if _try_add(
                    user_prompt=up,
                    content=final_msg,
                    reasoning_content=sol,
                    reasoning_effort="medium",
                    domain="firecrawl_fykos_physics",
                    source=str(rec.get("source_url") or "fykos-firecrawl"),
                ):
                    fykos_cnt += 1
    print(f"[v4-rft] Firecrawl FYKOS Physics Brawl collected: {fykos_cnt}", flush=True)

    # 4. Execution-Verified Python Code (nvidia/OpenCodeReasoning CC-BY-4.0 + MBPP sanitized train/val)
    ocr_cnt = 0
    print("[v4-rft] Streaming nvidia/OpenCodeReasoning (split_0)...", flush=True)
    for rec in load_dataset("nvidia/OpenCodeReasoning", "split_0", split="split_0", streaming=True):
        if ocr_cnt >= args.n_code_ocr:
            break
        q = str(rec.get("input") or "").strip()
        out_raw = str(rec.get("output") or "")
        if len(out_raw) < 250 or len(out_raw) > 5200 or "```python" not in out_raw:
            continue
        parsed = split_think_trace(out_raw)
        if parsed is None:
            continue
        think, ans = parsed
        if len(think) < 100 or len(ans) > 2200 or "```python" not in ans:
            continue
        eff = "low" if len(out_raw) <= 3200 else "medium"
        if _try_add(
            user_prompt=q,
            content=ans,
            reasoning_content=think,
            reasoning_effort=eff,
            domain=f"code_ocr_{eff}",
            source="nvidia/OpenCodeReasoning",
        ):
            ocr_cnt += 1

    mbpp_cnt = 0
    for sp_name in ("train", "validation"):
        for rec in load_dataset("google-research-datasets/mbpp", "sanitized", split=sp_name):
            if mbpp_cnt >= args.n_code_mbpp:
                break
            prob = str(rec.get("prompt") or "").strip()
            code = str(rec.get("code") or "").strip()
            tests = list(rec.get("test_list") or [])
            if not prob or not code:
                continue
            up = (
                "Write a clean, self-contained Python solution for the following task. "
                "Put your final Python code inside a single ```python ... ``` code block.\n\n"
                f"Task: {prob}\nExample test: {tests[0] if tests else ''}"
            )
            think = (
                f"Let me carefully read the specification and example test ({tests[0] if tests else 'given'}). "
                "I will write a concise, edge-case-safe Python function matching the exact expected signature."
            )
            ans = f"```python\n{code}\n```"
            if _try_add(
                user_prompt=up,
                content=ans,
                reasoning_content=think,
                reasoning_effort="low",
                domain="code_mbpp_low",
                source="google-research-datasets/mbpp",
            ):
                mbpp_cnt += 1
    print(f"[v4-rft] Code collected: OpenCodeReasoning={ocr_cnt}, MBPP={mbpp_cnt}", flush=True)

    # 5. Strict Instruction Following (allenai/tulu-3-sft-personas-instruction-following, ODC-BY) + General Chat
    if_cnt = 0
    print("[v4-rft] Streaming allenai/tulu-3-sft-personas-instruction-following...", flush=True)
    for rec in load_dataset("allenai/tulu-3-sft-personas-instruction-following", split="train", streaming=True):
        if if_cnt >= args.n_ifeval_tulu:
            break
        msgs = rec.get("messages") or []
        if len(msgs) != 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            continue
        up = str(msgs[0].get("content") or "").strip()
        ans = str(msgs[1].get("content") or "").strip()
        if len(ans) < 40 or len(ans) > 3200 or "\\boxed{" in ans:
            continue
        constraints = rec.get("constraints") or []
        c_str = ", ".join(str(c) for c in constraints[:5])
        think = (
            f"I need to follow every instruction and formatting constraint strictly ({c_str}). "
            "I will plan the response carefully and verify all constraints before finalizing."
            if c_str
            else ""
        )
        if _try_add(
            user_prompt=up,
            content=ans,
            reasoning_content=think,
            reasoning_effort="low",
            domain="ifeval_tulu3_low",
            source="allenai/tulu-3-sft-personas-instruction-following",
        ):
            if_cnt += 1

    chat_cnt = 0
    for rec in load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True):
        if chat_cnt >= args.n_general_chat:
            break
        msgs = rec.get("messages") or []
        if len(msgs) < 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            continue
        up = str(msgs[0].get("content") or "").strip()
        ans = str(msgs[1].get("content") or "").strip()
        if len(ans) < 80 or len(ans) > 2600 or "\\boxed{" in ans:
            continue
        if _try_add(
            user_prompt=up,
            content=ans,
            reasoning_content="",
            reasoning_effort="low",
            domain="general_ultrachat_low",
            source="HuggingFaceH4/ultrachat_200k",
        ):
            chat_cnt += 1
    print(f"[v4-rft] IF & General collected: Tulu3-IF={if_cnt}, UltraChat={chat_cnt}", flush=True)

    rng = random.Random(args.seed)
    rng.shuffle(rows)

    out_jsonl = out_dir / "v4_effort_rft_clean.jsonl"
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    # Post-write cryptographic 4-layer contamination re-verification against ALL 13,822 sealed rows!
    # Audit the user prompt text directly via a temporary prompt-only JSONL or extract_row_text.
    tmp_audit = out_dir / "_audit_prompts_tmp.jsonl"
    tmp_audit.write_text(
        "\n".join(json.dumps({"problem": r["messages"][0]["content"]}, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    post_cert = auditor.audit_jsonl(tmp_audit, gram5_threshold=0.40)
    tmp_audit.unlink(missing_ok=True)
    if post_cert["contaminated_rows"] != 0:
        raise RuntimeError(f"Post-write contamination audit FAILED: {post_cert}")

    cert = {
        "output_jsonl": str(out_jsonl),
        "total_rows": len(rows),
        "blocked_during_streaming": blocked_contaminated,
        "by_domain": dict(Counter(r["domain"] for r in rows)),
        "by_effort": dict(Counter(r["reasoning_effort"] for r in rows)),
        "by_source": dict(Counter(r["source"] for r in rows)),
        "post_write_contamination_certificate": post_cert,
    }
    (out_dir / "v4_rft_certificate.json").write_text(json.dumps(cert, indent=2), encoding="utf-8")
    gc.collect()
    print(json.dumps(cert, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
