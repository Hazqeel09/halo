#!/usr/bin/env python
"""Clean-checkout stock-vLLM evaluator for the 2025-2026 Muse-Glimmer-30B ft-meta frontier benchmark suite:
loads benchmarks directly from HuggingFace Hub, supports --adapter_path (local or HF Hub LoRA) and --seeds,
runs in ~12-15 min/seed on 1x B200/H200 via vLLM (skip_special_tokens=False), and logs strict & lenient Pass@1."""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.ft_meta.eval_glimmer_suite import (  # noqa: E402
    certify_paired,
    extract_boxed,
    extract_mcq_letter,
    extract_python_code,
    grader_harness_sha256,
    is_closed,
    math_equal,
    parse_muse_generation,
    run_python_script,
    sort_indices_by_length,
    verify_ifeval_row,
)

BASE_MODEL_ID = "meta-models/Muse-Glimmer-30B"
BASE_MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"

ALL_FRONTIER_BENCHMARKS: tuple[str, ...] = (
    "aime_2026",
    "hmmt_feb_2026",
    "hmmt_feb_2025",
    "brumo_2025",
    "gpqa_4096",
    "math500_4096",
    "humaneval_plus",
    "mbpp_plus",
    "bigcodebench_200",
    "supergpqa_300",
    "theoremqa_300",
    "mmlu_pro_500",
    "ifeval_541",
)

SAFE_BCB_LIBS: frozenset[str] = frozenset(
    {
        "math",
        "cmath",
        "statistics",
        "random",
        "itertools",
        "functools",
        "collections",
        "re",
        "json",
        "csv",
        "datetime",
        "time",
        "decimal",
        "fractions",
        "string",
        "heapq",
        "bisect",
        "array",
        "operator",
        "copy",
        "hashlib",
        "hmac",
        "base64",
        "binascii",
        "struct",
        "zlib",
        "gzip",
        "io",
        "os",
        "sys",
        "pathlib",
        "urllib",
        "html",
        "xml",
        "ast",
        "inspect",
        "types",
        "typing",
        "enum",
        "dataclasses",
        "abc",
        "textwrap",
        "difflib",
        "unicodedata",
        "calendar",
        "uuid",
        "secrets",
        "ipaddress",
        "socket",
        "shutil",
        "tempfile",
        "glob",
        "fnmatch",
        "sqlite3",
        "numpy",
        "sympy",
    }
)


def stratified_round_robin(rows: list[dict[str, Any]], key: str, limit: int) -> list[dict[str, Any]]:
    """Deterministic round-robin stratification across categories (disciplines/subjects)."""
    if limit <= 0:
        return []
    by_k: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_k[str(r.get(key) or "other")].append(r)
    keys = sorted(by_k)
    out: list[dict[str, Any]] = []
    idx = 0
    while len(out) < limit and keys:
        progressed = False
        for k in keys:
            bucket = by_k[k]
            if idx < len(bucket):
                out.append(bucket[idx])
                progressed = True
                if len(out) >= limit:
                    break
        if not progressed:
            break
        idx += 1
    return out


def match_theoremqa_bool(pred: str | None, gold: str) -> bool:
    """Exact boolean equivalence for TheoremQA bool answers, invariant to LaTeX text/font wrappers."""
    if pred is None:
        return False
    s = pred.strip()
    for _ in range(3):
        prev = s
        s = re.sub(r"\{\\(?:rm|bf|it|sf|tt)\s+([^{}]*)\}", r"\1", s)
        s = re.sub(
            r"\\(?:text|mathrm|mathbf|textbf|textrm|textit|operatorname|mbox)\s*\{([^{}]*)\}",
            r"\1",
            s,
        )
        if s == prev:
            break
    p = re.sub(r"\\[,;!:.\s]", "", s).strip(" .${}").lower()
    g = gold.strip().lower()
    if g in ("true", "yes"):
        return p in ("true", "yes")
    if g in ("false", "no"):
        return p in ("false", "no")
    return p == g


def prepend_missing_prompt_imports(code: str, prompt_prefix: str, entry_point: str) -> str:
    """Preserve top-level AST prompt imports without injecting docstring prose lines starting with ``from ``."""
    if not prompt_prefix:
        return code
    if entry_point and f"def {entry_point}" not in code:
        return prompt_prefix + "\n" + code
    import_lines: list[str] = []
    try:
        tree = ast.parse(prompt_prefix)
        src_lines = prompt_prefix.splitlines()
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                stmt = "\n".join(src_lines[node.lineno - 1 : (node.end_lineno or node.lineno)]).strip()
                if stmt and stmt not in code:
                    import_lines.append(stmt)
    except SyntaxError:
        # Fallback for partial stubs: scan ONLY unindented top-level lines strictly before the first def/class!
        for ln in prompt_prefix.splitlines():
            if ln.startswith(("def ", "class ")):
                break
            if ln.startswith(("import ", "from ")) and ln.strip() not in code:
                import_lines.append(ln.strip())
    return ("\n".join(import_lines) + "\n" + code) if import_lines else code


def _score_hep(args: tuple[str, str, str, str]) -> int:
    content, prompt_prefix, test_block, entry_point = args
    if not content.strip():
        return 0
    code = extract_python_code(content)
    if not code.strip():
        return 0
    code = prepend_missing_prompt_imports(code, prompt_prefix, entry_point)
    return 1 if run_python_script(f"{code}\n\n{test_block}\n\ncheck({entry_point})\n", timeout_sec=5.0) else 0


def _score_mbpp_plus(args: tuple[str, list[str], str]) -> int:
    content, test_imports, test_block = args
    if not content.strip():
        return 0
    code = extract_python_code(content)
    if not code.strip():
        return 0
    imp = "\n".join(test_imports)
    return 1 if run_python_script(f"{imp}\n{code}\n\n{test_block}\n", timeout_sec=5.0) else 0


def _score_bcb(args: tuple[str, str, str, str]) -> int:
    content, code_prompt, test_block, entry_point = args
    if not content.strip():
        return 0
    code = extract_python_code(content)
    if not code.strip():
        return 0
    code = prepend_missing_prompt_imports(code, code_prompt, entry_point)
    script = (
        f"{code}\n\n{test_block}\n\n"
        "if __name__ == '__main__':\n"
        "    import unittest as _ut\n"
        "    _res = _ut.main(verbosity=0, exit=False)\n"
        "    if not _res.result.wasSuccessful() or _res.result.testsRun == 0:\n"
        "        raise SystemExit(1)\n"
    )
    return 1 if run_python_script(script, timeout_sec=10.0) else 0


def load_frontier_suite(benchmarks: list[str], *, cache_json: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """Load requested 2025-2026 benchmarks from an optional local cache JSON or live from HuggingFace Hub."""
    cached = json.loads(cache_json.read_text(encoding="utf-8")) if (cache_json and cache_json.exists()) else {}
    load_dataset: Any = None
    hf_image: Any = None

    def _ensure_hf() -> tuple[Any, Any]:
        nonlocal load_dataset, hf_image
        if load_dataset is None:
            from datasets import Image as _Image  # noqa: PLC0415
            from datasets import load_dataset as _load_dataset  # noqa: PLC0415

            load_dataset, hf_image = _load_dataset, _Image
        return load_dataset, hf_image

    suite: dict[str, list[dict[str, Any]]] = {}
    for bk in benchmarks:
        if bk in cached:
            suite[bk] = cached[bk]
            continue
        if bk == "ifeval_541" and "ifeval_541_exact" in cached:
            suite[bk] = cached["ifeval_541_exact"]
            continue
        _ld, _img = _ensure_hf()
        if bk in ("aime_2026", "hmmt_feb_2026", "hmmt_feb_2025", "brumo_2025"):
            ds = _ld(f"MathArena/{bk}", split="train")
            suite[bk] = [
                {"id": f"{bk}_{i}", "problem": str(r["problem"]), "answer": str(r["answer"]).strip()}
                for i, r in enumerate(ds)
            ]
        elif bk == "math500_4096":
            ds = _ld("HuggingFaceH4/MATH-500", split="test")
            suite[bk] = [
                {"id": f"math500_{i}", "problem": str(r["problem"]), "answer": str(r["answer"]).strip()}
                for i, r in enumerate(ds)
            ]
        elif bk == "gpqa_4096":
            ds = _ld("fingertap/GPQA-Diamond", split="test")
            suite[bk] = [
                {"id": f"gpqa_{i}", "question": str(r["question"]), "answer": str(r["answer"]).strip().upper()}
                for i, r in enumerate(ds)
            ]
        elif bk == "humaneval_plus":
            ds = _ld("evalplus/humanevalplus", split="test")
            suite[bk] = [
                {
                    "task_id": str(r["task_id"]),
                    "prompt": str(r["prompt"]),
                    "entry_point": str(r["entry_point"]),
                    "test": str(r["test"]),
                }
                for r in ds
            ]
        elif bk == "mbpp_plus":
            ds = _ld("evalplus/mbppplus", split="test")
            suite[bk] = [
                {
                    "task_id": str(r["task_id"]),
                    "prompt": str(r["prompt"]),
                    "test_imports": list(r.get("test_imports") or []),
                    "test_list": list(r.get("test_list") or []),
                    "test": str(r["test"]),
                }
                for r in ds
            ]
        elif bk == "bigcodebench_200":
            ds = _ld("bigcode/bigcodebench", split="v0.1.4")
            safe = []
            for r in ds:
                rl = ast.literal_eval(r["libs"]) if isinstance(r.get("libs"), str) else list(r.get("libs") or [])
                libs = [str(x).split(".")[0].strip() for x in rl]
                if all(lib in SAFE_BCB_LIBS for lib in libs):
                    safe.append(
                        {
                            "task_id": str(r["task_id"]),
                            "instruct_prompt": str(r["instruct_prompt"]),
                            "code_prompt": str(r["code_prompt"]),
                            "entry_point": str(r["entry_point"]),
                            "test": str(r["test"]),
                            "libs": libs,
                        }
                    )
            suite[bk] = safe[:200]
        elif bk == "supergpqa_300":
            ds = _ld("m-a-p/SuperGPQA", split="train")
            rows = [
                {
                    "id": str(r["uuid"]),
                    "question": str(r["question"]),
                    "options": list(r["options"]),
                    "answer": str(r["answer_letter"]).strip().upper(),
                    "discipline": str(r["discipline"]),
                }
                for r in ds
                if r.get("options") and r.get("answer_letter")
            ]
            suite[bk] = stratified_round_robin(rows, "discipline", 300)
        elif bk == "theoremqa_300":
            ds = _ld("TIGER-Lab/TheoremQA", split="test").cast_column("Picture", _img(decode=False))
            rows = [
                {
                    "id": f"thqa_{i}",
                    "problem": str(r["Question"]),
                    "answer": str(r["Answer"]).strip(),
                    "answer_type": str(r["Answer_type"]),
                }
                for i, r in enumerate(ds)
                if r["Picture"] is None and str(r["Answer_type"]) in ("float", "integer", "bool")
            ]
            suite[bk] = stratified_round_robin(rows, "answer_type", 300)
        elif bk == "mmlu_pro_500":
            ds = _ld("TIGER-Lab/MMLU-Pro", split="test")
            rows = [
                {
                    "id": str(r.get("question_id", i)),
                    "question": str(r["question"]),
                    "options": list(r["options"]),
                    "answer": str(r["answer"]).strip().upper(),
                    "category": str(r["category"]),
                }
                for i, r in enumerate(ds)
                if r.get("options") and r.get("answer")
            ]
            suite[bk] = stratified_round_robin(rows, "category", 500)
        elif bk == "ifeval_541":
            ds = _ld("google/IFEval", split="train")
            suite[bk] = [
                {
                    "key": int(r["key"]),
                    "prompt": str(r["prompt"]),
                    "instruction_id_list": list(r["instruction_id_list"]),
                    "kwargs": [dict(k) for k in r["kwargs"]],
                }
                for r in ds
            ]
        else:
            raise ValueError(f"Unknown benchmark {bk!r}. Valid: {ALL_FRONTIER_BENCHMARKS}")
    return suite


def _repo_provenance(repo: Path) -> dict[str, Any]:
    try:
        sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        diff = subprocess.check_output(["git", "-C", str(repo), "diff"], text=True)
        return {
            "git_sha": sha,
            "git_dirty": bool(diff.strip()),
            "git_diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
        }
    except Exception:
        return {"git_sha": "unknown", "git_dirty": False, "git_diff_sha256": ""}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Clean-checkout stock-vLLM evaluator for Muse-Glimmer-30B ft-meta.")
    p.add_argument("--model_name_or_path", default=BASE_MODEL_ID)
    p.add_argument("--model_revision", default=BASE_MODEL_REV)
    p.add_argument("--adapter_path", default="", help="Optional LoRA adapter directory or HF repo ID.")
    p.add_argument(
        "--compare_base", action="store_true", help="Also evaluate base in the same vLLM engine for paired stats."
    )
    p.add_argument("--benchmarks", default=",".join(ALL_FRONTIER_BENCHMARKS))
    p.add_argument(
        "--seeds", default="42", help="Comma-separated seeds (seed 0 runs greedy T=0.0; multi-seed runs T=0.6)."
    )
    p.add_argument(
        "--budget_mode",
        choices=("unconstrained", "capped"),
        default="unconstrained",
        help="'unconstrained' uses 16384t for high/xhigh GPQA/AIME/HMMT & 2048t for IFEval so Base never truncates; "
        "'capped' runs legacy 4096t/1024t budget-constrained efficiency checks.",
    )
    p.add_argument("--cache_json", default="", help="Optional pre-cached eval JSON path.")
    p.add_argument("--output_json", required=True)
    p.add_argument("--dry_run", action="store_true", help="Validate CLI args & print plan without loading vLLM.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    for b in benches:
        if b not in ALL_FRONTIER_BENCHMARKS:
            raise ValueError(f"Unknown benchmark {b!r}. Supported: {ALL_FRONTIER_BENCHMARKS}")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    plan = {
        "model_name_or_path": args.model_name_or_path,
        "model_revision": args.model_revision,
        "adapter_path": args.adapter_path or None,
        "compare_base": bool(args.compare_base),
        "benchmarks": benches,
        "seeds": seeds,
        "budget_mode": args.budget_mode,
        "grader_sha256": grader_harness_sha256(),
        "provenance": _repo_provenance(repo),
    }
    if args.dry_run:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps({"dry_run": True, **plan}, indent=2), encoding="utf-8")
        print(json.dumps({"dry_run": True, **plan}, indent=2), flush=True)
        return 0

    from transformers import AutoTokenizer  # noqa: PLC0415
    from vllm import LLM, SamplingParams  # noqa: PLC0415
    from vllm.lora.request import LoRARequest  # noqa: PLC0415

    t0 = time.time()
    suite = load_frontier_suite(benches, cache_json=Path(args.cache_json) if args.cache_json else None)
    tok = AutoTokenizer.from_pretrained(args.model_name_or_path, revision=args.model_revision)
    tok.chat_template = (repo / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja").read_text(
        encoding="utf-8"
    )
    stop_ids = sorted(
        {tid for tid in (tok.eos_token_id, tok.convert_tokens_to_ids("<|eot|>")) if isinstance(tid, int) and tid >= 0}
    )

    use_lora = bool(args.adapter_path)
    max_model_len = 20480 if args.budget_mode == "unconstrained" else 10240
    llm = LLM(
        model=args.model_name_or_path,
        revision=args.model_revision,
        dtype="bfloat16",
        enable_lora=use_lora,
        max_lora_rank=64 if use_lora else 16,
        max_model_len=max_model_len,
        max_num_seqs=256,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.90,
    )

    arms: list[tuple[str, LoRARequest | None]] = []
    if args.compare_base or not use_lora:
        arms.append(("base", None))
    if use_lora:
        arms.append(("candidate", LoRARequest("candidate_lora", 1, args.adapter_path)))

    def _render(text: str, effort: str) -> str:
        return tok.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, reasoning_effort=effort
        )

    def _gen(
        prompts: list[str], *, max_new: int, lr: LoRARequest | None, seed: int, temp: float
    ) -> tuple[list[str], list[int], list[str]]:
        # Fixed sorted-length batch layout eliminates prompt-order BF16 split-KV jitter across runs (CE-7).
        order, inv = sort_indices_by_length(prompts)
        ordered_prompts = [prompts[i] for i in order]
        sp = SamplingParams(
            temperature=temp,
            top_p=0.95 if temp > 0 else 1.0,
            max_tokens=max_new,
            stop_token_ids=stop_ids,
            skip_special_tokens=False,
            seed=seed,
        )
        outs = llm.generate(ordered_prompts, sp, lora_request=lr)
        return (
            [outs[inv[i]].outputs[0].text for i in range(len(prompts))],
            [len(outs[inv[i]].outputs[0].token_ids) for i in range(len(prompts))],
            [str(getattr(outs[inv[i]].outputs[0], "finish_reason", "unknown")) for i in range(len(prompts))],
        )

    results_by_seed: dict[str, Any] = {}
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        for s_idx, seed in enumerate(seeds):
            temp = 0.0 if (len(seeds) == 1 or s_idx == 0) else 0.6
            seed_rep: dict[str, Any] = {}
            for arm_name, lr in arms:
                arm_res: dict[str, Any] = {}
                raw_dump: dict[str, list[str]] = {}
                for bk in benches:
                    items = suite[bk]
                    if bk in (
                        "aime_2026",
                        "hmmt_feb_2026",
                        "hmmt_feb_2025",
                        "brumo_2025",
                        "math500_4096",
                        "theoremqa_300",
                    ):
                        unconstrained = args.budget_mode == "unconstrained"
                        eff, cap = (
                            ("high", 4096 if unconstrained else 2048)
                            if bk == "theoremqa_300"
                            else (
                                ("high", 8192 if unconstrained else 4096)
                                if bk == "math500_4096"
                                else ("xhigh", 16384 if unconstrained else 4096)
                            )
                        )
                        prompts = [
                            _render(
                                "Solve the following problem step by step. Put ONLY your final exact answer inside \\boxed{}.\n\n"
                                + x["problem"],
                                eff,
                            )
                            for x in items
                        ]
                        raws, lens, freasons = _gen(prompts, max_new=cap, lr=lr, seed=seed, temp=temp)
                        outs_s, outs_l, closed_flags = [], [], []
                        for raw, fr, x in zip(raws, freasons, items, strict=True):
                            rt, ct = parse_muse_generation(raw)
                            closed = is_closed(ct, fr)
                            closed_flags.append(closed)
                            ps = extract_boxed(ct) if closed else None
                            pf = extract_boxed(ct) or extract_boxed(rt)
                            if str(x.get("answer_type") or "") == "bool":
                                outs_s.append(int(closed and match_theoremqa_bool(ps, x["answer"])))
                                outs_l.append(int(match_theoremqa_bool(pf, x["answer"])))
                            else:
                                allow_round = bk == "theoremqa_300" and str(x.get("answer_type") or "") == "float"
                                outs_s.append(
                                    int(
                                        closed
                                        and ps is not None
                                        and math_equal(ps, x["answer"], allow_decimal_rounding=allow_round)
                                    )
                                )
                                outs_l.append(int(math_equal(pf, x["answer"], allow_decimal_rounding=allow_round)))
                        arm_res[bk] = {
                            "n": len(items),
                            "effort": eff,
                            "max_tokens": cap,
                            "strict_pass1": round(float(np.mean(outs_s)), 4),
                            "lenient_pass1": round(float(np.mean(outs_l)), 4),
                            "stop_rate": round(float(np.mean([fr == "stop" for fr in freasons])), 4),
                            "closed_rate": round(float(np.mean(closed_flags)), 4),
                            "mean_tokens": round(float(np.mean(lens)), 1),
                            "strict_outcomes": outs_s,
                            "outcomes": outs_l,
                            "closed_flags": closed_flags,
                            "finish_reasons": freasons,
                        }
                        raw_dump[bk] = raws
                    elif bk in ("gpqa_4096", "supergpqa_300", "mmlu_pro_500"):
                        unconstrained = args.budget_mode == "unconstrained"
                        eff, cap = (
                            ("xhigh", 16384 if unconstrained else 4096)
                            if bk == "gpqa_4096"
                            else (
                                ("high", 8192 if unconstrained else 2048)
                                if bk == "supergpqa_300"
                                else ("medium", 2048 if unconstrained else 1024)
                            )
                        )
                        letters = "ABCDEFGHIJ"
                        prompts = [
                            _render(
                                (
                                    "Answer the following multiple-choice question. Reason carefully step by step, then put ONLY the single capital letter of the correct option inside \\boxed{}.\n\n"
                                    + (
                                        x["question"]
                                        if bk == "gpqa_4096"
                                        else f"Question: {x['question']}\n\nOptions:\n"
                                        + "\n".join(f"{letters[k]}. {o}" for k, o in enumerate(x["options"][:10]))
                                    )
                                ),
                                eff,
                            )
                            for x in items
                        ]
                        raws, lens, freasons = _gen(prompts, max_new=cap, lr=lr, seed=seed, temp=temp)
                        closed_flags = [
                            is_closed(parse_muse_generation(r)[1], fr) for r, fr in zip(raws, freasons, strict=True)
                        ]
                        outs_s = [
                            int(cl and extract_mcq_letter(parse_muse_generation(r)[1], "") == x["answer"])
                            for r, cl, x in zip(raws, closed_flags, items, strict=True)
                        ]
                        outs_l = [
                            int(extract_mcq_letter(*parse_muse_generation(r)[::-1]) == x["answer"])
                            for r, x in zip(raws, items, strict=True)
                        ]
                        arm_res[bk] = {
                            "n": len(items),
                            "effort": eff,
                            "max_tokens": cap,
                            "strict_pass1": round(float(np.mean(outs_s)), 4),
                            "lenient_pass1": round(float(np.mean(outs_l)), 4),
                            "stop_rate": round(float(np.mean([fr == "stop" for fr in freasons])), 4),
                            "closed_rate": round(float(np.mean(closed_flags)), 4),
                            "mean_tokens": round(float(np.mean(lens)), 1),
                            "strict_outcomes": outs_s,
                            "outcomes": outs_l,
                            "closed_flags": closed_flags,
                            "finish_reasons": freasons,
                        }
                        raw_dump[bk] = raws
                    elif bk == "humaneval_plus":
                        code_cap = 3072 if args.budget_mode == "unconstrained" else 1536
                        prompts = [
                            _render(
                                f"Complete the following Python function cleanly and handle all edge cases. Return the complete implementation inside a single ```python ... ``` block.\n\n```python\n{x['prompt']}\n```",
                                "medium",
                            )
                            for x in items
                        ]
                        raws, lens, freasons = _gen(prompts, max_new=code_cap, lr=lr, seed=seed, temp=temp)
                        closed_flags = [
                            is_closed(parse_muse_generation(r)[1], fr) for r, fr in zip(raws, freasons, strict=True)
                        ]
                        outs_raw = list(
                            pool.map(
                                _score_hep,
                                [
                                    (parse_muse_generation(r)[1], x["prompt"], x["test"], x["entry_point"])
                                    for r, x in zip(raws, items, strict=True)
                                ],
                            )
                        )
                        outs = [int(cl and o) for cl, o in zip(closed_flags, outs_raw, strict=True)]
                        arm_res[bk] = {
                            "n": len(items),
                            "effort": "medium",
                            "max_tokens": code_cap,
                            "strict_pass1": round(float(np.mean(outs)), 4),
                            "stop_rate": round(float(np.mean([fr == "stop" for fr in freasons])), 4),
                            "closed_rate": round(float(np.mean(closed_flags)), 4),
                            "mean_tokens": round(float(np.mean(lens)), 1),
                            "strict_outcomes": outs,
                            "outcomes": outs,
                            "closed_flags": closed_flags,
                            "finish_reasons": freasons,
                        }
                        raw_dump[bk] = raws
                    elif bk == "mbpp_plus":
                        code_cap = 3072 if args.budget_mode == "unconstrained" else 1536
                        prompts = [
                            _render(
                                f"{x['prompt']}\n\nYour code must define the exact function tested below:\n```python\n"
                                + "\n".join(x["test_list"][:2])
                                + "\n```\nReturn the complete Python solution inside a single ```python ... ``` block.",
                                "medium",
                            )
                            for x in items
                        ]
                        raws, lens, freasons = _gen(prompts, max_new=code_cap, lr=lr, seed=seed, temp=temp)
                        closed_flags = [
                            is_closed(parse_muse_generation(r)[1], fr) for r, fr in zip(raws, freasons, strict=True)
                        ]
                        outs_raw = list(
                            pool.map(
                                _score_mbpp_plus,
                                [
                                    (parse_muse_generation(r)[1], x["test_imports"], x["test"])
                                    for r, x in zip(raws, items, strict=True)
                                ],
                            )
                        )
                        outs = [int(cl and o) for cl, o in zip(closed_flags, outs_raw, strict=True)]
                        arm_res[bk] = {
                            "n": len(items),
                            "effort": "medium",
                            "max_tokens": code_cap,
                            "strict_pass1": round(float(np.mean(outs)), 4),
                            "stop_rate": round(float(np.mean([fr == "stop" for fr in freasons])), 4),
                            "closed_rate": round(float(np.mean(closed_flags)), 4),
                            "mean_tokens": round(float(np.mean(lens)), 1),
                            "strict_outcomes": outs,
                            "outcomes": outs,
                            "closed_flags": closed_flags,
                            "finish_reasons": freasons,
                        }
                        raw_dump[bk] = raws
                    elif bk == "bigcodebench_200":
                        code_cap = 4096 if args.budget_mode == "unconstrained" else 1536
                        prompts = [
                            _render(
                                f"{x['instruct_prompt']}\n\nReturn your complete self-contained Python implementation inside a single ```python ... ``` block.",
                                "medium",
                            )
                            for x in items
                        ]
                        raws, lens, freasons = _gen(prompts, max_new=code_cap, lr=lr, seed=seed, temp=temp)
                        closed_flags = [
                            is_closed(parse_muse_generation(r)[1], fr) for r, fr in zip(raws, freasons, strict=True)
                        ]
                        outs_raw = list(
                            pool.map(
                                _score_bcb,
                                [
                                    (parse_muse_generation(r)[1], x["code_prompt"], x["test"], x["entry_point"])
                                    for r, x in zip(raws, items, strict=True)
                                ],
                            )
                        )
                        outs = [int(cl and o) for cl, o in zip(closed_flags, outs_raw, strict=True)]
                        arm_res[bk] = {
                            "n": len(items),
                            "effort": "medium",
                            "max_tokens": code_cap,
                            "strict_pass1": round(float(np.mean(outs)), 4),
                            "stop_rate": round(float(np.mean([fr == "stop" for fr in freasons])), 4),
                            "closed_rate": round(float(np.mean(closed_flags)), 4),
                            "mean_tokens": round(float(np.mean(lens)), 1),
                            "strict_outcomes": outs,
                            "outcomes": outs,
                            "closed_flags": closed_flags,
                            "finish_reasons": freasons,
                        }
                        raw_dump[bk] = raws
                    elif bk == "ifeval_541":
                        if_cap = 2048 if args.budget_mode == "unconstrained" else 1024
                        raws, lens, freasons = _gen(
                            [_render(x["prompt"], "low") for x in items], max_new=if_cap, lr=lr, seed=seed, temp=temp
                        )
                        closed_flags = [
                            is_closed(parse_muse_generation(r)[1], fr) for r, fr in zip(raws, freasons, strict=True)
                        ]
                        outs = [
                            int(cl and verify_ifeval_row(parse_muse_generation(r)[1], x))
                            for r, cl, x in zip(raws, closed_flags, items, strict=True)
                        ]
                        arm_res[bk] = {
                            "n": len(items),
                            "effort": "low",
                            "max_tokens": if_cap,
                            "strict_pass1": round(float(np.mean(outs)), 4),
                            "stop_rate": round(float(np.mean([fr == "stop" for fr in freasons])), 4),
                            "closed_rate": round(float(np.mean(closed_flags)), 4),
                            "mean_tokens": round(float(np.mean(lens)), 1),
                            "strict_outcomes": outs,
                            "outcomes": outs,
                            "closed_flags": closed_flags,
                            "finish_reasons": freasons,
                        }
                        raw_dump[bk] = raws
                seed_rep[arm_name] = arm_res
                with gzip.open(
                    out_path.parent / f"{out_path.stem}_{arm_name}_seed{seed}_raw.json.gz", "wt", encoding="utf-8"
                ) as gz:
                    json.dump(raw_dump, gz, ensure_ascii=False)
            if "base" in seed_rep and "candidate" in seed_rep:
                pa = [v for bk in benches for v in seed_rep["candidate"][bk]["strict_outcomes"]]
                pb = [v for bk in benches for v in seed_rep["base"][bk]["strict_outcomes"]]
                seed_rep["paired_candidate_vs_base_pooled_strict"] = certify_paired(pa, pb)
                # Also report strict paired delta ONLY on items where BOTH Base and Candidate closed naturally!
                ca_bc: list[int] = []
                ba_bc: list[int] = []
                for bk in benches:
                    b_cl = seed_rep["base"][bk]["closed_flags"]
                    c_cl = seed_rep["candidate"][bk]["closed_flags"]
                    b_o = seed_rep["base"][bk]["strict_outcomes"]
                    c_o = seed_rep["candidate"][bk]["strict_outcomes"]
                    for i_item in range(len(b_o)):
                        if b_cl[i_item] and c_cl[i_item]:
                            ca_bc.append(c_o[i_item])
                            ba_bc.append(b_o[i_item])
                if ca_bc:
                    seed_rep["paired_both_closed_pooled_strict"] = certify_paired(ca_bc, ba_bc)
            results_by_seed[str(seed)] = seed_rep

    final = {**plan, "results_by_seed": results_by_seed, "elapsed_sec": round(time.time() - t0, 1)}
    out_path.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in final.items() if k != "results_by_seed"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
