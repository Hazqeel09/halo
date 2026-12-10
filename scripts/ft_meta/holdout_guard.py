#!/usr/bin/env python
"""Error-budgeted HoldoutGuard and e-BH multi-benchmark certification ledger (inspired by arah.eval.evalues).

Tracks every sealed evaluation query against a fixed family-wise/FDR alpha budget using anytime-valid predictable
GRAPA e-values, exact two-sided McNemar tests, and 10,000-resample paired bootstrap 95% confidence intervals."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from scripts.ft_meta.eval_glimmer_suite import certify_paired


def e_bh_discoveries(e_values: Mapping[str, float], *, alpha: float = 0.05) -> dict[str, Any]:
    """Benjamini-Hochberg for e-values (Wang & Ramdas, 2022): valid under arbitrary dependence across benchmarks.

    Sorts ``K`` e-values descending ``e_(1) >= ... >= e_(K)`` and finds the largest ``k`` with
    ``e_(k) >= K / (alpha * k)``. Returns rejected benchmark names and threshold diagnostics.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if not e_values:
        return {"alpha": alpha, "n_tests": 0, "n_discoveries": 0, "discoveries": [], "thresholds": {}}
    validated: list[tuple[str, float]] = []
    for k, v in e_values.items():
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0:
            raise ValueError(f"e-value for {k!r} must be finite and >= 0, got {v}")
        validated.append((k, fv))
    ordered = sorted(validated, key=lambda kv: kv[1], reverse=True)
    m = len(ordered)
    k_star = 0
    thresholds: dict[str, float] = {}
    for rank, (name, val) in enumerate(ordered, start=1):
        thr = float(m) / (alpha * float(rank))
        thresholds[name] = round(thr, 4)
        if val >= thr:
            k_star = rank
    discoveries = [name for name, _ in ordered[:k_star]]
    return {
        "alpha": alpha,
        "n_tests": m,
        "n_discoveries": k_star,
        "discoveries": discoveries,
        "thresholds": thresholds,
    }


class HoldoutGuard:
    """Append-only sealed evaluation ledger enforcing a strict maximum query budget and e-BH FDR control."""

    def __init__(self, ledger_path: str | Path, *, max_sealed_queries: int = 4, alpha: float = 0.05) -> None:
        if max_sealed_queries < 1:
            raise ValueError(f"max_sealed_queries must be >= 1, got {max_sealed_queries}")
        if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        self.ledger_path = Path(ledger_path)
        self.max_sealed_queries = int(max_sealed_queries)
        self.alpha = float(alpha)

    def _read_entries(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        with self.ledger_path.open("r", encoding="utf-8") as fh:
            return [json.loads(ln) for ln in fh if ln.strip()]

    @property
    def entries(self) -> list[dict[str, Any]]:
        return self._read_entries()

    @property
    def queries_used(self) -> int:
        return len(self._read_entries())

    def record_sealed_comparison(
        self,
        *,
        candidate_name: str,
        baseline_name: str,
        benchmark_outcomes: Mapping[str, tuple[Sequence[int], Sequence[int]]],
        seed: int = 42,
    ) -> dict[str, Any]:
        """Certify ``candidate_name`` vs ``baseline_name`` across sealed benchmarks and append to the ledger.

        Raises ``RuntimeError`` if the sealed query budget has already been exhausted (prevents silent p-hacking).
        """
        prior = self._read_entries()
        if prior:
            prev_max = int(prior[0].get("max_sealed_queries", self.max_sealed_queries))
            prev_alpha = float(prior[0].get("query_alpha", self.alpha / prev_max)) * prev_max
            if prev_max != self.max_sealed_queries or abs(prev_alpha - self.alpha) > 1e-9:
                raise RuntimeError(
                    f"HoldoutGuard ledger mismatch at {self.ledger_path}: existing ledger was created with "
                    f"max_sealed_queries={prev_max}, alpha={prev_alpha:.6g}, refusing new settings "
                    f"max_sealed_queries={self.max_sealed_queries}, alpha={self.alpha:.6g}."
                )
        if len(prior) >= self.max_sealed_queries:
            raise RuntimeError(
                f"HoldoutGuard budget exhausted ({len(prior)}/{self.max_sealed_queries} sealed queries used at "
                f"{self.ledger_path}). Refusing further sealed peeking."
            )
        per_bench: dict[str, dict[str, Any]] = {}
        e_vals: dict[str, float] = {}
        pooled_a: list[int] = []
        pooled_b: list[int] = []
        pooled_ids: list[str] = []
        for bench, (out_a, out_b) in sorted(benchmark_outcomes.items()):
            a_list = [int(x) for x in out_a]
            b_list = [int(x) for x in out_b]
            if any(v not in (0, 1) for v in a_list) or any(v not in (0, 1) for v in b_list):
                raise ValueError(f"Benchmark {bench!r} outcomes must be binary 0/1 indicators.")
            bench_ids = [f"{bench}:{i}" for i in range(len(a_list))]
            cert = certify_paired(a_list, b_list, seed=seed, item_ids=bench_ids)
            per_bench[bench] = cert
            e_vals[bench] = float(cert["grapa_e_value"])
            pooled_a.extend(a_list)
            pooled_b.extend(b_list)
            pooled_ids.extend(bench_ids)

        # Spend Bonferroni share alpha / max_sealed_queries so family-wise/FDR control holds across all sealed queries.
        query_alpha = self.alpha / float(self.max_sealed_queries)
        ebh = e_bh_discoveries(e_vals, alpha=query_alpha)
        pooled = certify_paired(pooled_a, pooled_b, seed=seed, item_ids=pooled_ids) if pooled_a else None

        entry = {
            "query_index": len(prior) + 1,
            "max_sealed_queries": self.max_sealed_queries,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "candidate": candidate_name,
            "baseline": baseline_name,
            "query_alpha": query_alpha,
            "per_benchmark": per_bench,
            "pooled_all": pooled,
            "e_bh": ebh,
        }
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry
