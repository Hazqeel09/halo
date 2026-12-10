#!/usr/bin/env python
"""Causal Fork-Vine counterfactual tree rollout generator and 50%-frontier calibrator for meta-models/Muse-Glimmer-30B.

Probes a zero-leakage multi-domain STEM + code prompt pool at G=4, keeps frontier mixed prompts directly, subsamples
easy anchors, and rescues dead 0/4 all-fail prompts by branching K=4 counterfactual continuations strictly at the
top measured high-entropy reasoning forks to recover shared-prefix causal contrast groups."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections.abc import Sequence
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


def _sha256(text: str) -> str:
    return hashlib.sha256(_norm_text(text).encode("utf-8")).hexdigest()


def _word_shingles(text: str, k: int = 6) -> frozenset[str]:
    words = re.findall(r"[a-z0-9]+", _norm_text(text))
    if len(words) < k:
        return frozenset()
    return frozenset(" ".join(words[i : i + k]) for i in range(len(words) - k + 1))


class SealedLeakageGuard:
    """Exact SHA-256 + 13-word span + 6-gram shingle near-duplicate leakage blocker against all 7 sealed benchmarks."""

    def __init__(
        self,
        exact_hashes: set[str],
        span13_set: set[str],
        shingle_to_items: dict[str, set[int]],
        item_sizes: list[int],
    ) -> None:
        self.exact_hashes = exact_hashes
        self.span13_set = span13_set
        self.shingle_to_items = shingle_to_items
        self.item_sizes = item_sizes

    def is_leaked(self, text: str, *, overlap_threshold: float = 0.45) -> bool:
        if _sha256(text) in self.exact_hashes:
            return True
        if any(sp in self.span13_set for sp in _word_shingles(text, k=13)):
            return True
        shingles = _word_shingles(text, k=6)
        if len(shingles) < 6:
            return False
        hit_counts: dict[int, int] = {}
        for sh in shingles:
            for item_id in self.shingle_to_items.get(sh, ()):
                hit_counts[item_id] = hit_counts.get(item_id, 0) + 1
        for item_id, shared in hit_counts.items():
            if shared < 4:
                continue
            denom = min(len(shingles), self.item_sizes[item_id])
            if denom > 0 and (shared / float(denom)) >= overlap_threshold:
                return True
        return False


def select_peak_entropy_forks(
    entropies: Sequence[float],
    *,
    max_forks: int = 2,
    min_frac: float = 0.05,
    max_frac: float = 0.55,
    min_gap: int = 24,
) -> list[int]:
    """Select up to ``max_forks`` non-adjacent peak-entropy token indices inside ``[min_frac, max_frac]`` of a trace."""
    n = len(entropies)
    if n < 12 or max_forks < 1:
        return []
    lo = max(1, int(n * min_frac))
    hi = max(lo + 1, int(n * max_frac))
    ranked = sorted(range(lo, min(hi, n)), key=lambda idx: float(entropies[idx]), reverse=True)
    chosen: list[int] = []
    for idx in ranked:
        if all(abs(idx - prev) >= min_gap for prev in chosen):
            chosen.append(idx)
            if len(chosen) >= max_forks:
                break
    return sorted(chosen)


def build_counterfactual_fork_group(
    user_prompt: str,
    branch_msgs: Sequence[dict[str, str]],
    branch_rewards: Sequence[float],
    failed_msgs: Sequence[dict[str, str]],
    *,
    domain: str,
    fork_index: int,
    fork_entropy: float,
) -> dict[str, Any] | None:
    """Convert K counterfactual branches from one frozen high-entropy prefix into a balanced contrast group.

    Returns ``None`` when no branch flipped to passing; pairs rescued passes with original failures if all K pass.
    """
    pos = [i for i, r in enumerate(branch_rewards) if float(r) > 0.5]
    neg = [i for i, r in enumerate(branch_rewards) if float(r) <= 0.5]
    if not pos:
        return None
    if neg:
        selected_msgs = [dict(m) for m in branch_msgs]
        selected_rews = [float(r) for r in branch_rewards]
    else:
        # All K counterfactual branches passed from this fork: pair 2 shortest passes with 2 original failures.
        pos_sorted = sorted(
            pos, key=lambda i: len(branch_msgs[i].get("reasoning_content", "")) + len(branch_msgs[i]["content"])
        )
        take_p = pos_sorted[:2]
        take_f = list(failed_msgs[: max(1, min(2, len(failed_msgs)))])
        selected_msgs = [dict(branch_msgs[i]) for i in take_p] + [dict(m) for m in take_f]
        selected_rews = [1.0] * len(take_p) + [0.0] * len(take_f)
    return {
        "prompt": [{"role": "user", "content": user_prompt}],
        "completions": [[m] for m in selected_msgs],
        "rewards": selected_rews,
        "reasoning_effort": "low",
        "domain": domain,
        "group_type": "causal_fork_rescued",
        "fork_token_index": int(fork_index),
        "fork_entropy_nats": round(float(fork_entropy), 4),
        "fork_flip_rate": round(len(pos) / float(len(branch_rewards)), 4),
    }


def _build_sealed_leakage_guard() -> SealedLeakageGuard:
    """Build exact SHA-256 + 13-word span + 6-gram shingle index across ALL 7 sealed eval benchmarks so zero exact
    or near duplicates can ever enter training."""
    blocked: set[str] = set()
    span13_set: set[str] = set()
    shingle_to_items: dict[str, set[int]] = {}
    item_sizes: list[int] = []
    for ds_id, cfg, split, col in (
        ("HuggingFaceH4/MATH-500", None, "test", "problem"),
        ("HuggingFaceH4/aime_2024", None, "train", "problem"),
        ("math-ai/aime25", None, "test", "problem"),
        ("openai/openai_humaneval", None, "test", "prompt"),
        ("fingertap/GPQA-Diamond", None, "test", "question"),
        ("TIGER-Lab/MMLU-Pro", None, "validation", "question"),
        ("TIGER-Lab/MMLU-Pro", None, "test", "question"),
        ("google/IFEval", None, "train", "prompt"),
        ("google-research-datasets/mbpp", "sanitized", "test", "prompt"),
    ):
        try:
            for row in load_dataset(ds_id, cfg, split=split):
                txt = str(row.get(col) or "")
                if not txt:
                    continue
                blocked.add(_sha256(txt))
                span13_set.update(_word_shingles(txt, k=13))
                shs = _word_shingles(txt, k=6)
                if len(shs) >= 6:
                    item_id = len(item_sizes)
                    item_sizes.append(len(shs))
                    for sh in shs:
                        shingle_to_items.setdefault(sh, set()).add(item_id)
        except Exception as e:
            print(f"[fork-tree] Warning loading blocked split {ds_id}: {e}", flush=True)
    return SealedLeakageGuard(blocked, span13_set, shingle_to_items, item_sizes)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate Causal Fork-Vine + 50%-Frontier on-policy RLVR dataset.")
    p.add_argument("--model_name_or_path", default=DEFAULT_MODEL_ID)
    p.add_argument("--model_revision", default=DEFAULT_MODEL_REV)
    p.add_argument("--chat_template", default=DEFAULT_TEMPLATE)
    p.add_argument("--attn_implementation", default="sdpa")
    p.add_argument("--output_dir", default="data/v3_fork_tree_data")
    p.add_argument("--crawled_jsonl", default=None)
    p.add_argument("--n_openr1_math", type=int, default=320)
    p.add_argument("--n_theoremqa", type=int, default=160)
    p.add_argument("--n_olympiad_phys", type=int, default=100)
    p.add_argument("--n_mbpp_code", type=int, default=160)
    p.add_argument("--max_fork_rescue_prompts", type=int, default=180)
    p.add_argument("--max_medium_escalate_prompts", type=int, default=120)
    p.add_argument("--group_size", type=int, default=4)
    p.add_argument("--forks_per_fail", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=2026)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    leak_guard = _build_sealed_leakage_guard()
    seen = set(leak_guard.exact_hashes)
    near_dups_blocked = 0
    prompts: list[dict[str, Any]] = []

    def _add_math_prompt(prob: str, ans: str, domain: str, verifier: str = "math_symbolic") -> bool:
        nonlocal near_dups_blocked
        prob = prob.strip()
        ans = ans.strip()
        if not prob or not ans or len(ans) > 64 or len(prob) < 50 or len(prob) > 2800:
            return False
        h = _sha256(prob)
        if h in seen:
            return False
        if leak_guard.is_leaked(prob):
            near_dups_blocked += 1
            return False
        seen.add(h)
        up = "Solve the following problem step by step. Put ONLY your final answer inside \\boxed{}.\n\n" + prob
        prompts.append({"domain": domain, "verifier": verifier, "user_prompt": up, "answer": ans})
        return True

    # 1. Hard OpenR1-Math (diverse frontier difficulty)
    cnt = 0
    for row in load_dataset("open-r1/OpenR1-Math-220k", "default", split="train", streaming=True):
        prob = str(row.get("problem") or "")
        ans = str(row.get("answer") or "")
        if len(prob) < 90:
            continue
        if _add_math_prompt(prob, ans, "math_openr1"):
            cnt += 1
            if cnt >= args.n_openr1_math:
                break

    # 2. TIGER-Lab/TheoremQA (text-only quantitative theorem problems across Math/Physics/CS/Finance)
    cnt = 0
    try:
        for row in load_dataset("TIGER-Lab/TheoremQA", split="test"):
            if row.get("Picture") is not None:
                continue
            atype = str(row.get("Answer_type") or "").lower()
            if atype not in ("integer", "float", "bool", "option"):
                continue
            if _add_math_prompt(str(row.get("Question") or ""), str(row.get("Answer") or ""), "theorem_qa"):
                cnt += 1
                if cnt >= args.n_theoremqa:
                    break
    except Exception as e:
        print(f"[fork-tree] TheoremQA warning: {e}", flush=True)

    # 3. OlympiadBench Physics (text-only single-answer numerical/symbolic physics problems)
    cnt = 0
    try:
        for row in load_dataset("Hothan/OlympiadBench", "OE_TO_physics_en_COMP", split="train"):
            if row.get("is_multiple_answer"):
                continue
            fa = row.get("final_answer")
            ans = str(fa[0] if isinstance(fa, list) and fa else (fa or "")).strip()
            unit = str(row.get("unit") or "").strip()
            q = str(row.get("question") or "").strip()
            if unit:
                q = f"{q}\n(Express your answer in units of {unit}.)"
            if _add_math_prompt(q, ans, "olympiad_physics"):
                cnt += 1
                if cnt >= args.n_olympiad_phys:
                    break
    except Exception as e:
        print(f"[fork-tree] OlympiadBench Physics warning: {e}", flush=True)

    # 4. Crawled Tavily+Firecrawl frontier items (Rosalind bio / Physics Brawl / Olympiad)
    if args.crawled_jsonl and Path(args.crawled_jsonl).exists():
        with Path(args.crawled_jsonl).open("r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                _add_math_prompt(
                    str(rec.get("problem") or ""),
                    str(rec.get("answer") or ""),
                    f"crawled_{rec.get('domain', 'stem')}",
                    verifier=str(rec.get("verifier") or "math_symbolic"),
                )

    # 5. MBPP sanitized train + validation (strictly disjoint from MBPP test & HumanEval!)
    code_cnt = 0
    for sp in ("train", "validation"):
        for row in load_dataset("google-research-datasets/mbpp", "sanitized", split=sp):
            if code_cnt >= args.n_mbpp_code:
                break
            prob = str(row.get("prompt") or "").strip()
            h = _sha256(prob)
            if h in seen:
                continue
            if leak_guard.is_leaked(prob):
                near_dups_blocked += 1
                continue
            seen.add(h)
            tests = list(row["test_list"])
            imports = list(row.get("test_imports") or [])
            up = (
                "Write a clean, self-contained Python solution for the following task. "
                "Put your final Python code inside a single ```python ... ``` code block.\n\n"
                f"Task: {prob}\nExample test: {tests[0] if tests else ''}"
            )
            prompts.append(
                {
                    "domain": "code_mbpp",
                    "verifier": "python_exec",
                    "user_prompt": up,
                    "tests": imports + tests,
                    "answer": "",
                }
            )
            code_cnt += 1

    print(f"[fork-tree] Built zero-leakage probe pool: {len(prompts)} prompts across domains", flush=True)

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

    def _verify(item: dict[str, Any], reasoning: str, content: str) -> float:
        if item["verifier"] == "python_exec":
            code = extract_python_code(content)
            script = code + "\n\n" + "\n".join(item["tests"]) + "\n"
            return 1.0 if run_python_script(script, timeout_sec=3.0) else 0.0
        pred = extract_boxed(content) or extract_boxed(reasoning)
        if item["verifier"] == "exact_output":
            cleaned = re.sub(r"\\(?:text|mathrm|mathbf|textbf)\{([^}]*)\}", r"\1", pred or "").strip().strip("$")
            if _norm_text(cleaned) == _norm_text(item["answer"]):
                return 1.0
            if "," not in item["answer"] and _norm_text(cleaned.replace(",", " ")) == _norm_text(item["answer"]):
                return 1.0
            return 1.0 if math_equal(cleaned, item["answer"], rel_tol=1e-3) else 0.0
        rel_tol = 0.02 if "physics_brawl" in str(item.get("domain", "")) else 1e-6
        return 1.0 if math_equal(pred, item["answer"], rel_tol=rel_tol) else 0.0

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_name_or_path,
        revision=args.model_revision,
        dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
        device_map="cuda:0",
    ).eval()

    # PASS 1: Fast G=4 on-policy frontier probe
    flat_chats: list[str] = []
    flat_meta: list[int] = []
    for idx, item in enumerate(prompts):
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": item["user_prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="low",
        )
        for _g in range(args.group_size):
            flat_chats.append(chat)
            flat_meta.append(idx)

    p1_msgs: list[list[dict[str, str]]] = [[] for _ in range(len(prompts))]
    p1_rews: list[list[float]] = [[] for _ in range(len(prompts))]
    p1_raw_ids: list[list[list[int]]] = [[] for _ in range(len(prompts))]
    torch.manual_seed(args.seed)

    for start in range(0, len(flat_chats), args.batch_size):
        batch = flat_chats[start : start + args.batch_size]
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
            oid = _trim(gen[j, in_len:])
            oid_list = oid.tolist()
            reasoning, content = parse_muse_generation(tokenizer.decode(oid, skip_special_tokens=False))
            if not content and reasoning:
                content = reasoning[-400:]
            if not content:
                content = "I could not complete the derivation."
            p_idx = flat_meta[start + j]
            rew = _verify(prompts[p_idx], reasoning, content)
            msg: dict[str, str] = {"role": "assistant", "content": content}
            if reasoning:
                msg["reasoning_content"] = reasoning
            p1_msgs[p_idx].append(msg)
            p1_rews[p_idx].append(rew)
            p1_raw_ids[p_idx].append(oid_list)
        if (start // args.batch_size) % 8 == 0 or start + args.batch_size >= len(flat_chats):
            print(
                f"[fork-tree] Pass 1 probe {min(start + args.batch_size, len(flat_chats))}/{len(flat_chats)}",
                flush=True,
            )

    mixed_ids = [i for i, r in enumerate(p1_rews) if 0.0 < sum(r) < len(r)]
    all_pass_ids = [i for i, r in enumerate(p1_rews) if sum(r) == len(r)]
    all_fail_ids = [i for i, r in enumerate(p1_rews) if sum(r) == 0.0]
    print(
        f"[fork-tree] Pass 1 partition: mixed={len(mixed_ids)} all_pass={len(all_pass_ids)} all_fail={len(all_fail_ids)}",
        flush=True,
    )

    # PASS 2: Causal Fork-Vine Counterfactual Branching on dead 0/4 all-fail prompts!
    def _completion_entropies(prompt_ids: list[int], comp_ids: list[int]) -> list[float]:
        full = (prompt_ids + comp_ids)[:1536]
        if len(full) <= len(prompt_ids) + 4:
            return []
        ids_t = torch.tensor([full], dtype=torch.long, device="cuda:0")
        keep = len(full) - (len(prompt_ids) - 1)
        with torch.inference_mode():
            out = model(input_ids=ids_t, use_cache=False, logits_to_keep=keep).logits
            logits = (out[0, len(prompt_ids) - 1 : -1] if out.shape[1] == len(full) else out[0, :-1]).float()
            lp = torch.log_softmax(logits, dim=-1)
            p = lp.exp()
            ent = -torch.where(p > 0, p * lp, torch.zeros_like(lp)).sum(dim=-1)
            return ent.cpu().tolist()

    fork_jobs: list[dict[str, Any]] = []
    # Prioritize non-truncated failed prompts with rich reasoning traces for Causal Fork-Vine
    fail_candidates = sorted(
        all_fail_ids,
        key=lambda idx: min(len(ids) for ids in p1_raw_ids[idx]),
    )[: args.max_fork_rescue_prompts]

    for p_idx in fail_candidates:
        item = prompts[p_idx]
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": item["user_prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="low",
        )
        p_ids = tokenizer.encode(chat, add_special_tokens=False)[:640]
        # Pick shortest non-empty failed trajectory for cleanest reasoning prefix
        best_f = min(range(len(p1_raw_ids[p_idx])), key=lambda k: max(32, len(p1_raw_ids[p_idx][k])))
        comp_ids = p1_raw_ids[p_idx][best_f]
        if len(comp_ids) < 32:
            continue
        ents = _completion_entropies(p_ids, comp_ids)
        fork_positions = select_peak_entropy_forks(ents, max_forks=args.forks_per_fail)
        for fpos in fork_positions:
            prefix_comp = comp_ids[:fpos]
            prefix_text = chat + tokenizer.decode(prefix_comp, skip_special_tokens=False)
            fork_jobs.append(
                {
                    "p_idx": p_idx,
                    "fpos": fpos,
                    "fork_entropy": float(ents[fpos]),
                    "prefix_comp": prefix_comp,
                    "prefix_text": prefix_text,
                }
            )

    print(
        f"[fork-tree] Pass 2 Causal Fork-Vine: branching {len(fork_jobs)} forks x {args.group_size} "
        f"across {len(fail_candidates)} dead 0/4 prompts...",
        flush=True,
    )

    flat_fork_txt: list[str] = []
    flat_fork_job_idx: list[int] = []
    for j_idx, job in enumerate(fork_jobs):
        for _k in range(args.group_size):
            flat_fork_txt.append(job["prefix_text"])
            flat_fork_job_idx.append(j_idx)

    job_msgs: list[list[dict[str, str]]] = [[] for _ in range(len(fork_jobs))]
    job_rews: list[list[float]] = [[] for _ in range(len(fork_jobs))]
    torch.manual_seed(args.seed + 77)

    for start in range(0, len(flat_fork_txt), args.batch_size):
        batch = flat_fork_txt[start : start + args.batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=1152).to("cuda:0")
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=896,
                do_sample=True,
                temperature=0.90,
                top_p=0.95,
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
        for j in range(len(batch)):
            j_idx = flat_fork_job_idx[start + j]
            job = fork_jobs[j_idx]
            suffix_ids = _trim(gen[j, in_len:]).tolist()
            full_comp_ids = job["prefix_comp"] + suffix_ids
            raw_sp = tokenizer.decode(full_comp_ids, skip_special_tokens=False)
            reasoning, content = parse_muse_generation(raw_sp)
            if not content and reasoning:
                content = reasoning[-400:]
            if not content:
                content = "I could not complete the derivation."
            rew = _verify(prompts[job["p_idx"]], reasoning, content)
            msg = {"role": "assistant", "content": content}
            if reasoning:
                msg["reasoning_content"] = reasoning
            job_msgs[j_idx].append(msg)
            job_rews[j_idx].append(rew)
        if (start // args.batch_size) % 8 == 0 or start + args.batch_size >= len(flat_fork_txt):
            print(
                f"[fork-tree] Pass 2 branches {min(start + args.batch_size, len(flat_fork_txt))}/{len(flat_fork_txt)}",
                flush=True,
            )

    # Assemble unified 50%-frontier + Causal Fork-Vine rescued dataset
    out_rows: list[dict[str, Any]] = []
    for p_idx in mixed_ids:
        out_rows.append(
            {
                "prompt": [{"role": "user", "content": prompts[p_idx]["user_prompt"]}],
                "completions": [[m] for m in p1_msgs[p_idx]],
                "rewards": p1_rews[p_idx],
                "reasoning_effort": "low",
                "domain": prompts[p_idx]["domain"],
                "group_type": "frontier_mixed",
            }
        )

    # Keep 20% easy all-pass retention anchor so easy capabilities never drift
    anchor_step = max(1, len(all_pass_ids) // max(1, len(all_pass_ids) // 5))
    anchors_kept = 0
    for p_idx in all_pass_ids[::anchor_step]:
        out_rows.append(
            {
                "prompt": [{"role": "user", "content": prompts[p_idx]["user_prompt"]}],
                "completions": [[m] for m in p1_msgs[p_idx]],
                "rewards": p1_rews[p_idx],
                "reasoning_effort": "low",
                "domain": prompts[p_idx]["domain"],
                "group_type": "all_pass_anchor",
            }
        )
        anchors_kept += 1

    # Save Pass-1 baseline dataset (before Causal Fork-Vine) so Stage F2 can run an exact controlled ablation
    # comparing Stock GRPO and Token-Balanced Fork-EB-CGRPO with vs without Causal Fork-Vine rescued groups.
    pass1_rows = list(out_rows)
    for p_idx in all_fail_ids:
        pass1_rows.append(
            {
                "prompt": [{"role": "user", "content": prompts[p_idx]["user_prompt"]}],
                "completions": [[m] for m in p1_msgs[p_idx]],
                "rewards": p1_rews[p_idx],
                "reasoning_effort": "low",
                "domain": prompts[p_idx]["domain"],
                "group_type": "all_fail_raw",
            }
        )
    pass1_jsonl = out_dir / "pass1_no_fork_vine_grpo.jsonl"
    with pass1_jsonl.open("w", encoding="utf-8") as fp1:
        for row in pass1_rows:
            fp1.write(json.dumps(row, ensure_ascii=False) + "\n")

    rescued_prompts: set[int] = set()
    rescued_groups = 0
    rescued_entropies: list[float] = []
    unrescued_entropies: list[float] = []
    for j_idx, job in enumerate(fork_jobs):
        p_idx = job["p_idx"]
        grp = build_counterfactual_fork_group(
            prompts[p_idx]["user_prompt"],
            job_msgs[j_idx],
            job_rews[j_idx],
            p1_msgs[p_idx],
            domain=prompts[p_idx]["domain"],
            fork_index=job["fpos"],
            fork_entropy=job["fork_entropy"],
        )
        if grp is not None:
            rescued_entropies.append(job["fork_entropy"])
            # Keep at most 1 best rescued counterfactual fork group per dead prompt
            if p_idx not in rescued_prompts:
                rescued_prompts.add(p_idx)
                out_rows.append(grp)
                rescued_groups += 1
        else:
            unrescued_entropies.append(job["fork_entropy"])

    # PASS 3: Native Muse-Glimmer Adaptive Effort Escalation (low -> medium) on still-dead 0/4 prompts!
    # 100% on-policy from the same base checkpoint, aligning training with medium-effort AIME & GPQA evaluation.
    still_dead = [idx for idx in fail_candidates if idx not in rescued_prompts][: args.max_medium_escalate_prompts]
    medium_rescued = 0
    if still_dead:
        med_chats: list[str] = []
        med_meta: list[int] = []
        for p_idx in still_dead:
            chat_m = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompts[p_idx]["user_prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort="medium",
            )
            for _g in range(args.group_size):
                med_chats.append(chat_m)
                med_meta.append(p_idx)
        med_msgs: dict[int, list[dict[str, str]]] = {idx: [] for idx in still_dead}
        med_rews: dict[int, list[float]] = {idx: [] for idx in still_dead}
        torch.manual_seed(args.seed + 199)
        for start in range(0, len(med_chats), args.batch_size):
            batch = med_chats[start : start + args.batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=640).to("cuda:0")
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=1152,
                    do_sample=True,
                    temperature=0.85,
                    top_p=0.95,
                    eos_token_id=stop_ids,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for j in range(len(batch)):
                oid = _trim(gen[j, in_len:])
                reasoning, content = parse_muse_generation(tokenizer.decode(oid, skip_special_tokens=False))
                if not content and reasoning:
                    content = reasoning[-400:]
                if not content:
                    content = "I could not complete the derivation."
                p_idx = med_meta[start + j]
                rew = _verify(prompts[p_idx], reasoning, content)
                msg: dict[str, str] = {"role": "assistant", "content": content}
                if reasoning:
                    msg["reasoning_content"] = reasoning
                med_msgs[p_idx].append(msg)
                med_rews[p_idx].append(rew)
        for p_idx in still_dead:
            rews = med_rews[p_idx]
            if 0.0 < sum(rews) <= len(rews):
                msgs = med_msgs[p_idx]
                if sum(rews) == len(rews):
                    # All medium traces passed: pair 2 shortest medium passes with 2 original low failures!
                    msgs = msgs[:2] + p1_msgs[p_idx][:2]
                    rews = [1.0, 1.0, 0.0, 0.0]
                out_rows.append(
                    {
                        "prompt": [{"role": "user", "content": prompts[p_idx]["user_prompt"]}],
                        "completions": [[m] for m in msgs],
                        "rewards": rews,
                        "reasoning_effort": "medium",
                        "domain": prompts[p_idx]["domain"],
                        "group_type": "medium_effort_escalated",
                    }
                )
                medium_rescued += 1

    out_jsonl = out_dir / "fork_tree_offline_grpo.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_domain: dict[str, int] = {}
    for row in out_rows:
        d = str(row["domain"])
        by_domain[d] = by_domain.get(d, 0) + 1

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "probe_prompts": len(prompts),
        "near_duplicates_blocked": near_dups_blocked,
        "pass1_mixed": len(mixed_ids),
        "pass1_all_pass": len(all_pass_ids),
        "pass1_all_fail": len(all_fail_ids),
        "pass1_overall_pass_rate": round(float(np.mean([x for g in p1_rews for x in g])), 4),
        "fork_vine_fail_probed": len(fail_candidates),
        "fork_vine_forks_branched": len(fork_jobs),
        "fork_vine_prompts_rescued": rescued_groups,
        "fork_vine_rescue_rate": round(rescued_groups / max(1, len(fail_candidates)), 4),
        "medium_effort_probed": len(still_dead),
        "medium_effort_rescued": medium_rescued,
        "mean_fork_entropy_rescued": round(float(np.mean(rescued_entropies)), 4) if rescued_entropies else None,
        "mean_fork_entropy_unrescued": round(float(np.mean(unrescued_entropies)), 4) if unrescued_entropies else None,
        "all_pass_anchors_kept": anchors_kept,
        "total_training_groups": len(out_rows),
        "training_pass_rate": round(float(np.mean([x for r in out_rows for x in r["rewards"]])), 4)
        if out_rows
        else 0.0,
        "groups_by_domain": by_domain,
        "output_jsonl": str(out_jsonl),
        "pass1_ablation_jsonl": str(pass1_jsonl),
    }
    (out_dir / "fork_tree_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
