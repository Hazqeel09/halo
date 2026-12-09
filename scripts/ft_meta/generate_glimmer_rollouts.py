#!/usr/bin/env python
"""Standalone zero-leakage on-policy rollout and privileged-teacher process scoring pipeline for
meta-models/Muse-Glimmer-30B (builds offline GRPO and mixed-outcome self-distillation JSONL splits)."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoTokenizer

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.ft_meta.eval_glimmer_suite import (  # noqa: E402
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REV,
    DEFAULT_TEMPLATE,
    extract_boxed,
    extract_python_code,
    math_equal,
    parse_muse_generation,
    run_python_script,
)


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate zero-leakage on-policy Muse-Glimmer-30B RLVR + SDPG datasets.")
    p.add_argument("--model_name_or_path", default=DEFAULT_MODEL_ID)
    p.add_argument("--model_revision", default=DEFAULT_MODEL_REV)
    p.add_argument("--chat_template", default=DEFAULT_TEMPLATE)
    p.add_argument("--attn_implementation", default="sdpa")
    p.add_argument("--output_dir", default="data/muse_glimmer_v2")
    p.add_argument("--n_math_prompts", type=int, default=200)
    p.add_argument("--n_code_prompts", type=int, default=96)
    p.add_argument("--group_size", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=2026)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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

    # Collect all held-out MATH-500 and AIME-2024 problem hashes so training prompts have zero overlap.
    blocked: set[str] = set()
    for row in load_dataset("HuggingFaceH4/MATH-500", split="test"):
        blocked.add(_norm_text(row["problem"]))
    for row in load_dataset("HuggingFaceH4/aime_2024", split="train"):
        blocked.add(_norm_text(row["problem"]))

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_name_or_path,
        revision=args.model_revision,
        dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
        device_map="cuda:0",
    ).eval()

    def _mean_completion_logprob(user_text: str, msg: dict[str, str]) -> float:
        p_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="low",
        )
        f_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}, msg],
            tokenize=False,
            add_generation_prompt=False,
            reasoning_effort="low",
        )
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        f_ids = tokenizer.encode(f_str, add_special_tokens=False)[:2048]
        prefix = 0
        lim = min(len(p_ids), len(f_ids))
        while prefix < lim and p_ids[prefix] == f_ids[prefix]:
            prefix += 1
        if prefix == 0 or len(f_ids) <= prefix + 1:
            return 0.0
        ids_t = torch.tensor([f_ids], dtype=torch.long, device="cuda:0")
        start_pos = prefix - 1
        with torch.inference_mode():
            keep = len(f_ids) - start_pos
            out = model(input_ids=ids_t, use_cache=False, logits_to_keep=keep).logits
            logits = (out[0, start_pos:-1] if out.shape[1] == len(f_ids) else out[0, :-1]).float()
            targets = ids_t[0, prefix:]
            n = min(logits.shape[0], targets.shape[0])
            logits, targets = logits[-n:], targets[-n:]
            lse = torch.logsumexp(logits, dim=-1)
            chosen = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            return float((chosen - lse).mean().item())

    summary: dict[str, Any] = {}

    # 1. On-policy math rollouts + answer-hinted teacher scoring
    stream = load_dataset("open-r1/OpenR1-Math-220k", "default", split="train", streaming=True)
    math_prompts: list[dict[str, str]] = []
    seen = set(blocked)
    skipped = 0
    for row in stream:
        prob = (row.get("problem") or "").strip()
        ans = str(row.get("answer") or "").strip()
        if not prob or not ans or len(ans) > 48 or len(prob) < 80:
            continue
        h = _norm_text(prob)
        if h in seen:
            continue
        seen.add(h)
        if skipped < 220:
            skipped += 1
            continue
        up = "Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\n" + prob
        math_prompts.append({"user_prompt": up, "answer": ans})
        if len(math_prompts) >= args.n_math_prompts:
            break

    flat_p = []
    flat_m = []
    for idx, row in enumerate(math_prompts):
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["user_prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="low",
        )
        for _g in range(args.group_size):
            flat_p.append(chat)
            flat_m.append((idx, row["answer"]))

    g_msgs: list[list[dict[str, str]]] = [[] for _ in range(len(math_prompts))]
    g_rews: list[list[float]] = [[] for _ in range(len(math_prompts))]
    torch.manual_seed(args.seed)
    for start in range(0, len(flat_p), args.batch_size):
        batch = flat_p[start : start + args.batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=640).to("cuda:0")
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=768,
                do_sample=True,
                temperature=0.85,
                top_p=0.95,
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
        for j in range(len(batch)):
            out_ids = _trim(gen[j, in_len:])
            reasoning, content = parse_muse_generation(tokenizer.decode(out_ids, skip_special_tokens=False))
            if not content and reasoning:
                content = reasoning[-400:]
            if not content:
                content = "I could not complete the derivation."
            idx, gold = flat_m[start + j]
            pred = extract_boxed(content) or extract_boxed(reasoning)
            msg: dict[str, str] = {"role": "assistant", "content": content}
            if reasoning:
                msg["reasoning_content"] = reasoning
            g_msgs[idx].append(msg)
            g_rews[idx].append(1.0 if math_equal(pred, gold) else 0.0)

    g_tscores: list[list[float]] = []
    for idx, row in enumerate(math_prompts):
        hint = f"\n[Hint] The correct answer is: {row['answer']}. Do NOT state that you were given the answer.\n"
        g_tscores.append(
            [
                round(
                    _mean_completion_logprob(row["user_prompt"] + hint, m)
                    - _mean_completion_logprob(row["user_prompt"], m),
                    5,
                )
                for m in g_msgs[idx]
            ]
        )

    with (
        (out_dir / "math_v2_offline_grpo.jsonl").open("w", encoding="utf-8") as fg,
        (out_dir / "math_v2_onpolicy_sdpg.jsonl").open("w", encoding="utf-8") as fs,
    ):
        for row, msgs, rews, ts in zip(math_prompts, g_msgs, g_rews, g_tscores, strict=True):
            fg.write(
                json.dumps(
                    {
                        "prompt": [{"role": "user", "content": row["user_prompt"]}],
                        "completions": [[m] for m in msgs],
                        "rewards": rews,
                        "teacher_scores": ts,
                        "reasoning_effort": "low",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            pos = [k for k, r in enumerate(rews) if r > 0.5]
            neg = [k for k, r in enumerate(rews) if r <= 0.5]
            if pos:
                best_p = min(pos, key=lambda k: len(msgs[k].get("reasoning_content", "")) + len(msgs[k]["content"]))
                fs.write(
                    json.dumps(
                        {
                            "messages": [{"role": "user", "content": row["user_prompt"]}, msgs[best_p]],
                            "answer": row["answer"],
                            "outcome": 1.0,
                            "reasoning_effort": "low",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            if neg:
                best_n = max(neg, key=lambda k: ts[k])
                fs.write(
                    json.dumps(
                        {
                            "messages": [{"role": "user", "content": row["user_prompt"]}, msgs[best_n]],
                            "answer": row["answer"],
                            "outcome": 0.0,
                            "reasoning_effort": "low",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    summary["math_pass_rate"] = round(float(np.mean([x for g in g_rews for x in g])), 4)

    # 2. On-policy MBPP Python code rollouts + execution verification + reference-solution teacher scoring
    mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
    code_prompts = []
    for i in range(min(args.n_code_prompts, len(mbpp))):
        row = mbpp[i]
        tests = list(row["test_list"])
        imports = list(row.get("test_imports") or [])
        up = (
            "Write a clean, self-contained Python solution for the following task. "
            "Put your final Python code inside a single ```python ... ``` code block.\n\n"
            f"Task: {row['prompt']}\nExample test: {tests[0] if tests else ''}"
        )
        code_prompts.append(
            {"user_prompt": up, "tests": imports + tests, "ref_code": str(row.get("code") or "").strip()}
        )

    flat_cp = []
    flat_cm = []
    for idx, row in enumerate(code_prompts):
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["user_prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="low",
        )
        for _g in range(args.group_size):
            flat_cp.append(chat)
            flat_cm.append((idx, row["tests"]))

    c_msgs: list[list[dict[str, str]]] = [[] for _ in range(len(code_prompts))]
    c_rews: list[list[float]] = [[] for _ in range(len(code_prompts))]
    torch.manual_seed(args.seed + 1)
    for start in range(0, len(flat_cp), args.batch_size):
        batch = flat_cp[start : start + args.batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda:0")
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
        for j in range(len(batch)):
            out_ids = _trim(gen[j, in_len:])
            reasoning, content = parse_muse_generation(tokenizer.decode(out_ids, skip_special_tokens=False))
            if not content and reasoning:
                content = reasoning[-400:]
            if not content:
                content = "```python\npass\n```"
            idx, tests = flat_cm[start + j]
            script = extract_python_code(content) + "\n\n" + "\n".join(tests) + "\n"
            msg = {"role": "assistant", "content": content}
            if reasoning:
                msg["reasoning_content"] = reasoning
            c_msgs[idx].append(msg)
            c_rews[idx].append(1.0 if run_python_script(script, timeout_sec=3.0) else 0.0)

    c_tscores: list[list[float]] = []
    for idx, row in enumerate(code_prompts):
        hint = (
            f"\n[Hint] A reference Python solution is:\n```python\n{row['ref_code']}\n```\n"
            "Do NOT state that you were given the solution.\n"
        )
        c_tscores.append(
            [
                round(
                    _mean_completion_logprob(row["user_prompt"] + hint, m)
                    - _mean_completion_logprob(row["user_prompt"], m),
                    5,
                )
                for m in c_msgs[idx]
            ]
        )

    with (out_dir / "code_v2_offline_grpo.jsonl").open("w", encoding="utf-8") as fc:
        for row, msgs, rews, ts in zip(code_prompts, c_msgs, c_rews, c_tscores, strict=True):
            fc.write(
                json.dumps(
                    {
                        "prompt": [{"role": "user", "content": row["user_prompt"]}],
                        "completions": [[m] for m in msgs],
                        "rewards": rews,
                        "teacher_scores": ts,
                        "reasoning_effort": "low",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    summary["code_pass_rate"] = round(float(np.mean([x for g in c_rews for x in g])), 4)
    summary["elapsed_sec"] = round(time.time() - t0, 1)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
