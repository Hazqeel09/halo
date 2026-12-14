#!/usr/bin/env python
"""Clean-checkout stock-vLLM evaluator for the v15 12-benchmark unconstrained 16K suite (N=3,791, zero HMMT).

Loads all 12 independent contamination-free benchmarks directly from HuggingFace Hub (or optional --cache_json),
imports fixed symmetric graders from eval_glimmer_suite.py & eval_frontier_2026_vllm.py (preserving exact
grader_sha256), evaluates Base and --adapter_path at unconstrained 16,384t/8,192t/4,096t/3,072t/2,048t budgets with
sorted-length batching, and logs strict Pass@1, Both-Closed paired stats, and gzipped raw generations."""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.ft_meta.eval_frontier_2026_vllm import (  # noqa: E402
    SAFE_BCB_LIBS,
    _score_bcb,
    _score_hep,
    _score_mbpp_plus,
    match_theoremqa_bool,
    stratified_round_robin,
)
from scripts.ft_meta.eval_glimmer_suite import (  # noqa: E402
    certify_paired,
    extract_boxed,
    extract_mcq_letter,
    grader_harness_sha256,
    is_closed,
    math_equal,
    parse_muse_generation,
    sort_indices_by_length,
    verify_ifeval_row,
)

BASE_MODEL_ID = "meta-models/Muse-Glimmer-30B"
BASE_MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"

PRIMARY_POOL_BENCHMARKS: tuple[str, ...] = (
    "gpqa_diamond",
    "aime_2026",
    "brumo_2025",
    "olympiadbench_150",
    "math500",
    "supergpqa_400",
    "theoremqa_400",
    "humaneval_plus",
    "mbpp_plus",
    "bigcodebench_200",
)
GENERAL_GUARD_BENCHMARKS: tuple[str, ...] = ("ifeval_541", "mmlu_pro_800")
V15_CLEAN12_BENCHMARKS: tuple[str, ...] = PRIMARY_POOL_BENCHMARKS + GENERAL_GUARD_BENCHMARKS

BENCH_BUDGETS: dict[str, tuple[str, int]] = {
    "gpqa_diamond": ("xhigh", 16384),
    "aime_2026": ("xhigh", 16384),
    "brumo_2025": ("xhigh", 16384),
    "olympiadbench_150": ("xhigh", 16384),
    "math500": ("high", 8192),
    "supergpqa_400": ("high", 8192),
    "theoremqa_400": ("high", 4096),
    "humaneval_plus": ("medium", 3072),
    "mbpp_plus": ("medium", 3072),
    "bigcodebench_200": ("medium", 4096),
    "ifeval_541": ("low", 2048),
    "mmlu_pro_800": ("medium", 2048),
}


def load_v15_clean12_suite(
    benchmarks: list[str], *, cache_json: Path | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Load the exact v15 12-benchmark clean unconstrained suite directly from HuggingFace Hub or local cache."""
    cached = json.loads(cache_json.read_text(encoding="utf-8")) if (cache_json and cache_json.exists()) else {}
    load_dataset = None
    hf_image = None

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
        _ld, _img = _ensure_hf()
        if bk in ("aime_2026", "brumo_2025"):
            ds = _ld(f"MathArena/{bk}", split="train")
            suite[bk] = [
                {"id": f"{bk}_{i}", "problem": str(r["problem"]), "answer": str(r["answer"]).strip()}
                for i, r in enumerate(ds)
            ]
        elif bk == "gpqa_diamond":
            ds = _ld("fingertap/GPQA-Diamond", split="test")
            suite[bk] = [
                {"id": f"gpqa_{i}", "question": str(r["question"]), "answer": str(r["answer"]).strip().upper()}
                for i, r in enumerate(ds)
            ]
        elif bk == "math500":
            ds = _ld("HuggingFaceH4/MATH-500", split="test")
            suite[bk] = [
                {"id": f"math500_{i}", "problem": str(r["problem"]), "answer": str(r["answer"]).strip()}
                for i, r in enumerate(ds)
            ]
        elif bk == "olympiadbench_150":
            rows = []
            for cfg_name, short in (("OE_TO_maths_en_COMP", "math"), ("OE_TO_physics_en_COMP", "phys")):
                ds = _ld("Hothan/OlympiadBench", cfg_name, split="train")
                for i, r in enumerate(ds):
                    fa = r.get("final_answer")
                    ans = str(fa[0]).strip() if isinstance(fa, list) and len(fa) == 1 else ""
                    if ans and not r.get("is_multiple_answer"):
                        rows.append(
                            {
                                "id": f"ob_OE_TO_{short}_{i}",
                                "problem": str(r["question"]),
                                "answer": ans,
                                "subject": cfg_name,
                            }
                        )
            suite[bk] = stratified_round_robin(rows, "subject", 150)
        elif bk == "supergpqa_400":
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
            suite[bk] = stratified_round_robin(rows, "discipline", 400)
        elif bk == "theoremqa_400":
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
            suite[bk] = stratified_round_robin(rows, "answer_type", 400)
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
        elif bk == "mmlu_pro_800":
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
            suite[bk] = stratified_round_robin(rows, "category", 800)
        else:
            raise ValueError(f"Unknown benchmark {bk!r}. Valid: {V15_CLEAN12_BENCHMARKS}")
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
    p = argparse.ArgumentParser(description="Clean-checkout v15 12-benchmark unconstrained 16K stock-vLLM evaluator.")
    p.add_argument("--model_name_or_path", default=BASE_MODEL_ID)
    p.add_argument("--model_revision", default=BASE_MODEL_REV)
    p.add_argument("--adapter_path", default="", help="Optional LoRA adapter directory or HF Hub repo ID.")
    p.add_argument("--compare_base", action="store_true", help="Also evaluate Base in the same vLLM engine.")
    p.add_argument("--benchmarks", default=",".join(V15_CLEAN12_BENCHMARKS))
    p.add_argument("--seeds", default="42", help="Comma-separated seeds (seed 0 runs T=0.0; extra seeds run T=0.6).")
    p.add_argument("--cache_json", default="", help="Optional pre-cached v15 suite JSON path.")
    p.add_argument("--output_json", required=True)
    p.add_argument("--dry_run", action="store_true", help="Validate CLI args & emit execution plan without GPU.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    for b in benches:
        if b not in V15_CLEAN12_BENCHMARKS:
            raise ValueError(f"Unknown benchmark {b!r}. Supported: {V15_CLEAN12_BENCHMARKS}")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    plan = {
        "suite": "v15_clean12_unconstrained",
        "model_name_or_path": args.model_name_or_path,
        "model_revision": args.model_revision,
        "adapter_path": args.adapter_path or None,
        "compare_base": bool(args.compare_base),
        "benchmarks": benches,
        "budgets": {b: {"effort": BENCH_BUDGETS[b][0], "max_tokens": BENCH_BUDGETS[b][1]} for b in benches},
        "seeds": seeds,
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
    suite = load_v15_clean12_suite(benches, cache_json=Path(args.cache_json) if args.cache_json else None)
    tok = AutoTokenizer.from_pretrained(args.model_name_or_path, revision=args.model_revision)
    tok.chat_template = (repo / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja").read_text(
        encoding="utf-8"
    )
    stop_ids = sorted(
        {tid for tid in (tok.eos_token_id, tok.convert_tokens_to_ids("<|eot|>")) if isinstance(tid, int) and tid >= 0}
    )

    use_lora = bool(args.adapter_path)
    llm = LLM(
        model=args.model_name_or_path,
        revision=args.model_revision,
        dtype="bfloat16",
        enable_lora=use_lora,
        max_lora_rank=64 if use_lora else 16,
        max_model_len=20480,
        max_num_seqs=256,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.92,
    )

    arms: list[tuple[str, LoRARequest | None]] = []
    if args.compare_base or not use_lora:
        arms.append(("base", None))
    if use_lora:
        adapter_dir = args.adapter_path
        if not Path(adapter_dir).exists():
            from huggingface_hub import snapshot_download  # noqa: PLC0415

            adapter_dir = snapshot_download(
                repo_id=adapter_dir,
                allow_patterns=["adapter_config.json", "adapter_model.*", "*.json", "*.jinja"],
            )
        arms.append(("candidate", LoRARequest("candidate_lora", 1, adapter_dir)))

    def _render(text: str, effort: str) -> str:
        return tok.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, reasoning_effort=effort
        )

    def _gen(
        prompts: list[str], *, max_new: int, lr: LoRARequest | None, seed: int, temp: float
    ) -> tuple[list[str], list[int], list[str]]:
        order, inv = sort_indices_by_length(prompts)
        sp = SamplingParams(
            temperature=temp,
            top_p=0.95 if temp > 0 else 1.0,
            max_tokens=max_new,
            stop_token_ids=stop_ids,
            skip_special_tokens=False,
            seed=seed,
        )
        outs = llm.generate([prompts[i] for i in order], sp, lora_request=lr)
        return (
            [outs[inv[i]].outputs[0].text for i in range(len(prompts))],
            [len(outs[inv[i]].outputs[0].token_ids) for i in range(len(prompts))],
            [str(getattr(outs[inv[i]].outputs[0], "finish_reason", "unknown")) for i in range(len(prompts))],
        )

    def _build_prompts(bk: str, items: list[dict[str, Any]]) -> list[str]:
        eff, _cap = BENCH_BUDGETS[bk]
        letters = "ABCDEFGHIJ"
        if bk in ("aime_2026", "brumo_2025", "olympiadbench_150", "math500", "theoremqa_400"):
            return [
                _render(
                    "Solve the following problem step by step. Put ONLY your final exact answer inside \\boxed{}.\n\n"
                    + x["problem"],
                    eff,
                )
                for x in items
            ]
        if bk in ("gpqa_diamond", "supergpqa_400", "mmlu_pro_800"):
            return [
                _render(
                    (
                        "Answer the following multiple-choice question. Reason carefully step by step, then put ONLY "
                        "the single capital letter of the correct option inside \\boxed{}.\n\n"
                        + (
                            x["question"]
                            if bk == "gpqa_diamond"
                            else f"Question: {x['question']}\n\nOptions:\n"
                            + "\n".join(f"{letters[k]}. {o}" for k, o in enumerate(x["options"][:10]))
                        )
                    ),
                    eff,
                )
                for x in items
            ]
        if bk == "humaneval_plus":
            return [
                _render(
                    "Complete the following Python function cleanly and handle all edge cases. Return the complete "
                    f"implementation inside a single ```python ... ``` block.\n\n```python\n{x['prompt']}\n```",
                    eff,
                )
                for x in items
            ]
        if bk == "mbpp_plus":
            return [
                _render(
                    f"{x['prompt']}\n\nYour code must define the exact function tested below:\n```python\n"
                    + "\n".join(x["test_list"][:2])
                    + "\n```\nReturn the complete Python solution inside a single ```python ... ``` block.",
                    eff,
                )
                for x in items
            ]
        if bk == "bigcodebench_200":
            return [
                _render(
                    f"{x['instruct_prompt']}\n\nReturn your complete self-contained Python implementation inside a "
                    "single ```python ... ``` block.",
                    eff,
                )
                for x in items
            ]
        return [_render(x["prompt"], eff) for x in items]

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results_by_seed: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for s_idx, seed in enumerate(seeds):
            temp = 0.0 if (len(seeds) == 1 or s_idx == 0) else 0.6
            seed_rep: dict[str, Any] = {}
            for arm_name, lr in arms:
                arm_res: dict[str, Any] = {}
                raw_dump: dict[str, dict[str, Any]] = {}
                for bk in benches:
                    items = suite[bk]
                    eff, cap = BENCH_BUDGETS[bk]
                    raws, lens, freasons = _gen(_build_prompts(bk, items), max_new=cap, lr=lr, seed=seed, temp=temp)
                    closed_flags = [
                        is_closed(parse_muse_generation(r)[1], fr) for r, fr in zip(raws, freasons, strict=True)
                    ]
                    outs: list[int] = []
                    if bk in ("aime_2026", "brumo_2025", "olympiadbench_150", "math500", "theoremqa_400"):
                        for r, cl, x in zip(raws, closed_flags, items, strict=True):
                            ct = parse_muse_generation(r)[1]
                            ps = extract_boxed(ct) if cl else None
                            if str(x.get("answer_type") or "") == "bool":
                                outs.append(int(cl and match_theoremqa_bool(ps, str(x["answer"]))))
                            else:
                                allow_round = bk == "theoremqa_400" and str(x.get("answer_type") or "") == "float"
                                outs.append(
                                    int(
                                        cl
                                        and ps is not None
                                        and math_equal(ps, str(x["answer"]), allow_decimal_rounding=allow_round)
                                    )
                                )
                    elif bk in ("gpqa_diamond", "supergpqa_400", "mmlu_pro_800"):
                        outs = [
                            int(cl and extract_mcq_letter(parse_muse_generation(r)[1], "") == str(x["answer"]).upper())
                            for r, cl, x in zip(raws, closed_flags, items, strict=True)
                        ]
                    elif bk == "humaneval_plus":
                        ro = list(
                            pool.map(
                                _score_hep,
                                [
                                    (parse_muse_generation(r)[1], x["prompt"], x["test"], x["entry_point"])
                                    for r, x in zip(raws, items, strict=True)
                                ],
                            )
                        )
                        outs = [int(cl and o) for cl, o in zip(closed_flags, ro, strict=True)]
                    elif bk == "mbpp_plus":
                        ro = list(
                            pool.map(
                                _score_mbpp_plus,
                                [
                                    (parse_muse_generation(r)[1], x["test_imports"], x["test"])
                                    for r, x in zip(raws, items, strict=True)
                                ],
                            )
                        )
                        outs = [int(cl and o) for cl, o in zip(closed_flags, ro, strict=True)]
                    elif bk == "bigcodebench_200":
                        ro = list(
                            pool.map(
                                _score_bcb,
                                [
                                    (parse_muse_generation(r)[1], x["code_prompt"], x["test"], x["entry_point"])
                                    for r, x in zip(raws, items, strict=True)
                                ],
                            )
                        )
                        outs = [int(cl and o) for cl, o in zip(closed_flags, ro, strict=True)]
                    else:
                        outs = [
                            int(cl and verify_ifeval_row(parse_muse_generation(r)[1], x))
                            for r, cl, x in zip(raws, closed_flags, items, strict=True)
                        ]
                    arm_res[bk] = {
                        "n": len(items),
                        "effort": eff,
                        "max_tokens": cap,
                        "strict_pass1": round(float(np.mean(outs)), 4),
                        "closed_rate": round(float(np.mean(closed_flags)), 4),
                        "stop_rate": round(float(np.mean([fr == "stop" for fr in freasons])), 4),
                        "mean_tokens": round(float(np.mean(lens)), 1),
                        "p90_tokens": round(float(np.percentile(lens, 90)), 1),
                        "strict_outcomes": outs,
                        "closed_flags": closed_flags,
                        "finish_reasons": freasons,
                        "tokens": lens,
                    }
                    raw_dump[bk] = {"raws": raws, "finish_reasons": freasons, "tokens": lens}
                seed_rep[arm_name] = arm_res
                with gzip.open(
                    out_path.parent / f"{out_path.stem}_{arm_name}_seed{seed}_raw.json.gz", "wt", encoding="utf-8"
                ) as gz:
                    json.dump(raw_dump, gz, ensure_ascii=False)

            if "base" in seed_rep and "candidate" in seed_rep:
                for pool_name, pool_bks in (
                    ("primary_capability_pool", [b for b in PRIMARY_POOL_BENCHMARKS if b in benches]),
                    ("general_guard", [b for b in GENERAL_GUARD_BENCHMARKS if b in benches]),
                    ("all_clean", list(benches)),
                ):
                    if not pool_bks:
                        continue
                    pa = [v for bk in pool_bks for v in seed_rep["candidate"][bk]["strict_outcomes"]]
                    pb = [v for bk in pool_bks for v in seed_rep["base"][bk]["strict_outcomes"]]
                    ca_bc, ba_bc = [], []
                    for bk in pool_bks:
                        for c_o, b_o, c_cl, b_cl in zip(
                            seed_rep["candidate"][bk]["strict_outcomes"],
                            seed_rep["base"][bk]["strict_outcomes"],
                            seed_rep["candidate"][bk]["closed_flags"],
                            seed_rep["base"][bk]["closed_flags"],
                            strict=True,
                        ):
                            if c_cl and b_cl:
                                ca_bc.append(c_o)
                                ba_bc.append(b_o)
                    seed_rep[f"paired_{pool_name}"] = {
                        "headline": certify_paired(pa, pb),
                        "both_closed": certify_paired(ca_bc, ba_bc) if ca_bc else None,
                    }
            results_by_seed[str(seed)] = seed_rep

    final = {**plan, "results_by_seed": results_by_seed, "elapsed_sec": round(time.time() - t0, 1)}
    out_path.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in final.items() if k != "results_by_seed"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
