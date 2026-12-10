#!/usr/bin/env python
"""Zero-GPU offline re-scoring CLI for saved raw evaluation generations using the current fixed graders, logging exact
grader harness SHA-256, headline vs. both-closed deltas, and clean-uncapped pooled certification."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.ft_meta.eval_frontier_2026_vllm import (  # noqa: E402
    ALL_FRONTIER_BENCHMARKS,
    _score_bcb,
    _score_hep,
    _score_mbpp_plus,
    load_frontier_suite,
    match_theoremqa_bool,
)
from scripts.ft_meta.eval_glimmer_suite import (  # noqa: E402
    certify_paired,
    extract_boxed,
    extract_mcq_letter,
    grader_harness_sha256,
    math_equal,
    parse_muse_generation,
    verify_ifeval_row,
)

CONTAMINATED_OR_NON_INDEPENDENT: frozenset[str] = frozenset(
    {
        "hmmt_feb_2026",
        "hmmt_feb_2025",
        "ifeval_atleast_stress_200",
        "atem_tool_dag_39",
    }
)


def _score_benchmark_offline(
    bk: str,
    raws: list[str],
    items: list[dict[str, Any]],
    pool: ThreadPoolExecutor,
) -> tuple[list[int], list[bool]]:
    if bk in (
        "aime_2026",
        "hmmt_feb_2026",
        "hmmt_feb_2025",
        "brumo_2025",
        "math500_4096",
        "theoremqa_300",
        "theoremqa_fresh_200",
        "olympiadbench_fresh_150",
    ):
        outs: list[int] = []
        closed: list[bool] = []
        for r, x in zip(raws, items, strict=True):
            _rt, ct = parse_muse_generation(r)
            cl = bool(ct.strip())
            closed.append(cl)
            ps = extract_boxed(ct) if cl else None
            if str(x.get("answer_type") or "") == "bool":
                outs.append(int(cl and match_theoremqa_bool(ps, str(x["answer"]))))
            else:
                allow_round = bk.startswith("theoremqa") and str(x.get("answer_type") or "") == "float"
                outs.append(
                    int(cl and ps is not None and math_equal(ps, str(x["answer"]), allow_decimal_rounding=allow_round))
                )
        return outs, closed
    if bk in ("gpqa_4096", "supergpqa_300", "supergpqa_fresh_300", "mmlu_pro_500", "mmlu_pro_fresh_500"):
        outs, closed = [], []
        for r, x in zip(raws, items, strict=True):
            _rt, ct = parse_muse_generation(r)
            cl = bool(ct.strip())
            closed.append(cl)
            outs.append(int(cl and extract_mcq_letter(ct, "") == str(x["answer"]).strip().upper()))
        return outs, closed
    if bk == "humaneval_plus":
        cts = [parse_muse_generation(r)[1] for r in raws]
        closed = [bool(c.strip()) for c in cts]
        outs = list(
            pool.map(
                _score_hep, [(c, x["prompt"], x["test"], x["entry_point"]) for c, x in zip(cts, items, strict=True)]
            )
        )
        return outs, closed
    if bk == "mbpp_plus":
        cts = [parse_muse_generation(r)[1] for r in raws]
        closed = [bool(c.strip()) for c in cts]
        outs = list(
            pool.map(_score_mbpp_plus, [(c, x["test_imports"], x["test"]) for c, x in zip(cts, items, strict=True)])
        )
        return outs, closed
    if bk in ("bigcodebench_200", "bigcodebench_fresh"):
        cts = [parse_muse_generation(r)[1] for r in raws]
        closed = [bool(c.strip()) for c in cts]
        outs = list(
            pool.map(
                _score_bcb,
                [(c, x["code_prompt"], x["test"], x["entry_point"]) for c, x in zip(cts, items, strict=True)],
            )
        )
        return outs, closed
    if bk in ("ifeval_541", "ifeval_atleast_stress_200"):
        outs, closed = [], []
        for r, x in zip(raws, items, strict=True):
            _rt, ct = parse_muse_generation(r)
            cl = bool(ct.strip())
            closed.append(cl)
            outs.append(int(cl and verify_ifeval_row(ct, x)))
        return outs, closed
    return [], []


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Zero-GPU offline re-scoring of saved raw evaluation generations.")
    p.add_argument("--raw_gz", required=True, help="Path to gzipped raw generations JSON ({arm: {bench: [raw...]}}).")
    p.add_argument("--cache_json", default="", help="Optional cached benchmark suite JSON matching the raw dump.")
    p.add_argument("--fresh_json", default="", help="Optional fresh-sealed suite JSON path.")
    p.add_argument("--baseline_arm", default="base")
    p.add_argument("--candidate_arm", default="v14C_full100")
    p.add_argument("--output_json", required=True)
    args = p.parse_args(argv)

    with gzip.open(args.raw_gz, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    suite = load_frontier_suite(
        list(ALL_FRONTIER_BENCHMARKS), cache_json=Path(args.cache_json) if args.cache_json else None
    )
    if args.fresh_json and Path(args.fresh_json).exists():
        suite.update(json.loads(Path(args.fresh_json).read_text(encoding="utf-8")))

    benches = [b for b in raw[args.baseline_arm] if b in suite]
    report: dict[str, Any] = {
        "grader_sha256": grader_harness_sha256(),
        "baseline_arm": args.baseline_arm,
        "candidate_arm": args.candidate_arm,
        "n_benchmarks_rescored": len(benches),
        "benchmarks": {},
    }
    pooled_b: list[int] = []
    pooled_c: list[int] = []
    bc_b: list[int] = []
    bc_c: list[int] = []
    uncap_b: list[int] = []
    uncap_c: list[int] = []
    clean_bc_b: list[int] = []
    clean_bc_c: list[int] = []

    with ThreadPoolExecutor(max_workers=12) as pool:
        for bk in benches:
            bo, bcl = _score_benchmark_offline(bk, raw[args.baseline_arm][bk], suite[bk], pool)
            co, ccl = _score_benchmark_offline(bk, raw[args.candidate_arm][bk], suite[bk], pool)
            n = len(bo)
            bm, cm = float(np.mean(bo)), float(np.mean(co))
            bcr, ccr = float(np.mean(bcl)), float(np.mean(ccl))
            both_idx = [i for i in range(n) if bcl[i] and ccl[i]]
            b_both = [bo[i] for i in both_idx]
            c_both = [co[i] for i in both_idx]
            both_d = (float(np.mean(c_both)) - float(np.mean(b_both))) if both_idx else 0.0
            rec = {
                "n": n,
                "base_pct": round(bm * 100.0, 2),
                "cand_pct": round(cm * 100.0, 2),
                "delta_pp": round((cm - bm) * 100.0, 2),
                "base_closed_pct": round(bcr * 100.0, 1),
                "cand_closed_pct": round(ccr * 100.0, 1),
                "n_both_closed": len(both_idx),
                "both_closed_delta_pp": round(both_d * 100.0, 2),
                "cap_confounded": bool(bcr < 0.95),
                "contaminated_or_non_independent": bk in CONTAMINATED_OR_NON_INDEPENDENT,
            }
            report["benchmarks"][bk] = rec
            pooled_b.extend(bo)
            pooled_c.extend(co)
            bc_b.extend(b_both)
            bc_c.extend(c_both)
            if not rec["contaminated_or_non_independent"]:
                clean_bc_b.extend(b_both)
                clean_bc_c.extend(c_both)
                if not rec["cap_confounded"]:
                    uncap_b.extend(bo)
                    uncap_c.extend(co)
            print(
                f"  {bk:26s} N={n:3d} Base={rec['base_pct']:5.2f}% Cand={rec['cand_pct']:5.2f}% "
                f"d={rec['delta_pp']:+6.2f}pp (BaseCl={rec['base_closed_pct']:5.1f}% "
                f"BothCl_d={rec['both_closed_delta_pp']:+6.2f}pp)",
                flush=True,
            )

    report["pooled_all"] = certify_paired(pooled_c, pooled_b)
    report["pooled_both_closed"] = certify_paired(bc_c, bc_b)
    report["pooled_clean_both_closed"] = certify_paired(clean_bc_c, clean_bc_b)
    report["pooled_clean_uncapped"] = certify_paired(uncap_c, uncap_b)
    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for k in ("pooled_all", "pooled_both_closed", "pooled_clean_both_closed", "pooled_clean_uncapped"):
        c = report[k]
        print(
            f"  {k:26s}: N={c['n']:4d} base={c['acc_b'] * 100:5.2f}% -> cand={c['acc_a'] * 100:5.2f}% "
            f"delta={c['delta'] * 100:+6.2f}pp ({c['wins_a']}W-{c['losses_a']}L, p={c['mcnemar_p_two_sided']:.3g})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
