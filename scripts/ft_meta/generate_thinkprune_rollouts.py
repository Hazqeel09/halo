#!/usr/bin/env python
"""Standalone bf16 on-policy ThinkPrune multi-domain RLVR rollout generator and 3-layer contamination curator for
meta-models/Muse-Glimmer-30B (consumes prompt JSONLs from scripts/ft_meta/build_v5_rlvr_prompts.py)."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.ft_meta.audit_contamination import ContaminationAuditor  # noqa: E402
from scripts.ft_meta.build_v5_rlvr_prompts import verify_rlvr_completion  # noqa: E402
from scripts.ft_meta.eval_glimmer_suite import (  # noqa: E402
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REV,
    DEFAULT_TEMPLATE,
    parse_muse_generation,
)

THINKPRUNE_BUCKETS: tuple[tuple[str, str, int, int], ...] = (
    ("low_mcq", "low", 448, 160),
    ("low_code", "low", 480, 160),
    ("low_math", "low", 640, 144),
    ("low_if", "low", 768, 128),
    ("med_sci", "medium", 768, 128),
    ("med_math", "medium", 1280, 96),
)


def _bucket_name(item: dict[str, Any]) -> str:
    eff = item["effort"]
    ver = item["verifier"]
    if eff == "low" and ver == "mcq_letter":
        return "low_mcq"
    if eff == "low" and ver == "python_exec":
        return "low_code"
    if eff == "low" and ver == "math_symbolic":
        return "low_math"
    if eff == "low" and ver == "if_constraints":
        return "low_if"
    if eff == "medium" and "osr2" in item["domain"]:
        return "med_sci"
    return "med_math"


def curate_rollout_groups(
    raw_groups: list[dict[str, Any]], *, all_pass_ratio: float = 0.55, all_pass_floor: int = 35, seed: int = 2028
) -> list[dict[str, Any]]:
    """Keep all mixed-outcome groups plus a bounded concise-preference slice of all-pass groups per domain."""
    rng = random.Random(seed)
    by_dom_mixed: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_dom_pass: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in raw_groups:
        sr = sum(row["rewards"])
        g = len(row["rewards"])
        dom = str(row.get("domain") or "unknown")
        if 0.0 < sr < g:
            by_dom_mixed[dom].append(row)
        elif sr == g:
            by_dom_pass[dom].append(row)
    curated: list[dict[str, Any]] = []
    for dom in sorted(set(by_dom_mixed) | set(by_dom_pass)):
        mx = by_dom_mixed[dom]
        ap = list(by_dom_pass[dom])
        rng.shuffle(ap)
        cap_ap = max(int(all_pass_floor), int(all_pass_ratio * len(mx)))
        curated.extend(mx)
        curated.extend(ap[:cap_ap])
    rng.shuffle(curated)
    return curated


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Generate on-policy bf16 ThinkPrune G=8 RLVR rollouts for Muse-Glimmer-30B."
    )
    p.add_argument("--prompts_jsonl", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--model_name_or_path", default=DEFAULT_MODEL_ID)
    p.add_argument("--model_revision", default=DEFAULT_MODEL_REV)
    p.add_argument("--adapter_path", default="")
    p.add_argument("--chat_template", default=DEFAULT_TEMPLATE)
    p.add_argument("--group_size", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.90)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--gram5_threshold", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=2028)
    args = p.parse_args(argv)

    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with Path(args.prompts_jsonl).open("r", encoding="utf-8") as fh:
        items = [json.loads(ln) for ln in fh if ln.strip()]

    tok = AutoTokenizer.from_pretrained(args.model_name_or_path, revision=args.model_revision)
    if args.chat_template and Path(args.chat_template).exists():
        tok.chat_template = Path(args.chat_template).read_text(encoding="utf-8")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    stop_ids = sorted(
        {tid for tid in (tok.eos_token_id, tok.convert_tokens_to_ids("<|eot|>")) if isinstance(tid, int) and tid >= 0}
    )
    stop_set = set(stop_ids)

    mdl = AutoModelForImageTextToText.from_pretrained(
        args.model_name_or_path,
        revision=args.model_revision,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda:0",
    ).eval()
    if args.adapter_path:
        mdl = PeftModel.from_pretrained(mdl, args.adapter_path).merge_and_unload().eval()

    torch.manual_seed(args.seed)
    raw_groups: list[dict[str, Any]] = []
    for bname, eff, max_new, bs in THINKPRUNE_BUCKETS:
        bucket = [it for it in items if _bucket_name(it) == bname]
        if not bucket:
            continue
        flat_chats: list[str] = []
        flat_idx: list[int] = []
        for bi, it in enumerate(bucket):
            chat = tok.apply_chat_template(
                [{"role": "user", "content": it["user_prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=eff,
            )
            for _ in range(args.group_size):
                flat_chats.append(chat)
                flat_idx.append(bi)
        order = sorted(range(len(flat_chats)), key=lambda k: len(flat_chats[k]))
        b_msgs: list[list[dict[str, str]]] = [[] for _ in range(len(bucket))]
        b_rews: list[list[float]] = [[] for _ in range(len(bucket))]
        for start in range(0, len(order), bs):
            idxs = order[start : start + bs]
            enc = tok(
                [flat_chats[k] for k in idxs], return_tensors="pt", padding=True, truncation=True, max_length=1024
            ).to("cuda:0")
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen = mdl.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    eos_token_id=stop_ids,
                    pad_token_id=tok.pad_token_id,
                )
            for j, orig_pos in enumerate(idxs):
                vals = gen[j, in_len:].cpu().tolist()
                end = len(vals)
                for idx_t, tok_id in enumerate(vals):
                    if tok_id in stop_set or tok_id == tok.pad_token_id:
                        end = idx_t + 1 if tok_id in stop_set else idx_t
                        break
                r_txt, c_txt = parse_muse_generation(tok.decode(vals[:end], skip_special_tokens=False))
                bi = flat_idx[orig_pos]
                rew = verify_rlvr_completion(bucket[bi], r_txt, c_txt)
                msg: dict[str, str] = {"role": "assistant", "content": c_txt if c_txt else ("" if r_txt else " ")}
                if r_txt:
                    msg["reasoning_content"] = r_txt
                b_msgs[bi].append(msg)
                b_rews[bi].append(rew)
        for bi, it in enumerate(bucket):
            raw_groups.append(
                {
                    "prompt": [{"role": "user", "content": it["user_prompt"]}],
                    "completions": [[m] for m in b_msgs[bi]],
                    "rewards": b_rews[bi],
                    "reasoning_effort": eff,
                    "domain": it["domain"],
                }
            )

    curated = curate_rollout_groups(raw_groups, seed=args.seed)
    raw_p = out_dir / "curated_raw.jsonl"
    clean_p = out_dir / "curated_clean.jsonl"
    raw_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in curated) + "\n", encoding="utf-8")
    auditor = ContaminationAuditor.from_sealed_benchmarks()
    before = auditor.audit_jsonl(raw_p, gram5_threshold=args.gram5_threshold, scrub_output=clean_p)
    after = auditor.audit_jsonl(clean_p, gram5_threshold=args.gram5_threshold)
    if after["contaminated_rows"] != 0:
        raise RuntimeError(f"Post-scrub contamination nonzero: {after}")
    cert = {
        "clean_path": str(clean_p),
        "raw_groups": len(raw_groups),
        "curated_clean_groups": after["clean_rows"],
        "elapsed_sec": round(time.time() - t0, 1),
        "before_audit": before,
        "after_scrub_audit": after,
    }
    (out_dir / "rollouts_certificate.json").write_text(json.dumps(cert, indent=2), encoding="utf-8")
    print(json.dumps({"clean_path": str(clean_p), "curated_clean_groups": after["clean_rows"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
