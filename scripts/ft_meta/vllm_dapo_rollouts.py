#!/usr/bin/env python
"""High-throughput vLLM B=256 continuous-batching + 2-Probe DAPO dynamic sampling + 4-tier Muse effort rollout
engine, Tufa Labs L26 straight-through residual reset & step-0 gradient cosine gate, and DongyunZou paired
A->B / B->A serving receipts."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.ft_meta.build_v8_broad_corpus import verify_v8_completion  # noqa: E402
from scripts.ft_meta.eval_glimmer_suite import parse_muse_generation  # noqa: E402
from scripts.ft_meta.probe_sd_calibrator import format_cf_sdpo_teacher_prompt  # noqa: E402

MUSE_EFFORT_BUDGETS: dict[str, int] = {
    "low": 1536,
    "medium": 2048,
    "high": 8192,
    "xhigh": 16384,
}


def effort_adaptive_probe_size(effort: str, *, default_probe: int = 2, hard_probe: int = 4) -> int:
    """Effort-adaptive DAPO probe size: uses ``hard_probe`` (default 4) on ``high``/``xhigh`` frontier prompts so
    solvable ``p = 0.25`` items survive at 68.0% instead of 37.5%, while keeping ``default_probe`` (2) on easy tiers."""
    if default_probe < 1 or hard_probe < default_probe:
        raise ValueError(f"Expected 1 <= default_probe <= hard_probe, got ({default_probe}, {hard_probe})")
    return int(hard_probe) if str(effort).strip().lower() in ("high", "xhigh", "max") else int(default_probe)


@dataclass(frozen=True)
class TwoProbeDAPOStats:
    """Exact accounting of 2-probe DAPO dynamic sampling compute savings and mixed-frontier yield."""

    total_prompts: int
    expanded_mixed: int
    dropped_all_pass: int
    routed_hard_sdpo: int
    total_rollouts_generated: int
    static_g8_rollouts: int
    compute_savings_ratio: float


def plan_two_probe_dapo(
    probe_rewards_by_prompt: list[list[float]],
    *,
    g_full: int = 8,
    pass_threshold: float = 0.999,
) -> tuple[list[int], list[int], list[int], TwoProbeDAPOStats]:
    """Partition prompts after G_probe cheap rollouts into ``(mixed_to_expand, all_pass_drop, all_fail_sdpo_queue)``.

    Guarantees exact rollout conservation: ``total_rollouts = sum(len(p)) + len(mixed) * (g_full - g_probe)`` and
    strictly ``compute_savings_ratio >= 1.0`` whenever ``g_probe <= g_full``.
    """
    if g_full < 2:
        raise ValueError(f"g_full must be >= 2, got {g_full}")
    mixed: list[int] = []
    all_pass: list[int] = []
    hard_fail: list[int] = []
    probe_rollouts = 0
    extra_rollouts = 0
    for idx, rewards in enumerate(probe_rewards_by_prompt):
        g_probe = len(rewards)
        if g_probe < 1 or g_probe > g_full:
            raise ValueError(f"Prompt {idx} probe size {g_probe} must lie in [1, {g_full}]")
        probe_rollouts += g_probe
        n_pass = sum(1 for r in rewards if float(r) >= pass_threshold)
        if n_pass == g_probe:
            all_pass.append(idx)
        elif n_pass == 0:
            hard_fail.append(idx)
        else:
            mixed.append(idx)
            extra_rollouts += g_full - g_probe
    total_gen = probe_rollouts + extra_rollouts
    static_gen = len(probe_rewards_by_prompt) * g_full
    savings = (float(static_gen) / float(total_gen)) if total_gen > 0 else 1.0
    stats = TwoProbeDAPOStats(
        total_prompts=len(probe_rewards_by_prompt),
        expanded_mixed=len(mixed),
        dropped_all_pass=len(all_pass),
        routed_hard_sdpo=len(hard_fail),
        total_rollouts_generated=total_gen,
        static_g8_rollouts=static_gen,
        compute_savings_ratio=round(savings, 4),
    )
    return mixed, all_pass, hard_fail, stats


# --------------------------------------------------------------------------- Tufa Labs L26 Residual Reset & Grad Gate


class MuseLayerResidualResetHook:
    """Tufa Labs 1-layer straight-through residual reset (``h_l <- h_l + sg(h_sampler - h_l)``) for Muse-Glimmer L26.

    Forward value equals ``h_sampler`` bit-for-bit while backward Jacobian flows cleanly through the live trainer
    activation ``h_l`` (zero gradient blocked at the reset boundary).
    """

    def __init__(self, target_module: torch.nn.Module) -> None:
        self._module = target_module
        self._sampler_hidden: torch.Tensor | None = None
        self._handle: Any = None
        self.last_l2_mismatch: float = 0.0

    def arm(self, sampler_hidden: torch.Tensor) -> None:
        self._sampler_hidden = sampler_hidden.detach()

    def clear(self) -> None:
        self._sampler_hidden = None

    def _hook(self, _module: torch.nn.Module, _inp: Any, output: Any) -> Any:
        if self._sampler_hidden is None:
            return output
        if isinstance(output, tuple):
            h_live = output[0]
            h_mu = self._sampler_hidden.to(device=h_live.device, dtype=h_live.dtype)
            if h_mu.shape != h_live.shape:
                raise ValueError(
                    f"Residual reset shape mismatch: live {tuple(h_live.shape)} vs sampler {tuple(h_mu.shape)}"
                )
            with torch.no_grad():
                self.last_l2_mismatch = float(torch.linalg.vector_norm((h_mu - h_live).float()).item())
            h_reset = h_live + (h_mu - h_live).detach()
            return (h_reset, *output[1:])
        h_live = output
        h_mu = self._sampler_hidden.to(device=h_live.device, dtype=h_live.dtype)
        if h_mu.shape != h_live.shape:
            raise ValueError(
                f"Residual reset shape mismatch: live {tuple(h_live.shape)} vs sampler {tuple(h_mu.shape)}"
            )
        with torch.no_grad():
            self.last_l2_mismatch = float(torch.linalg.vector_norm((h_mu - h_live).float()).item())
        return h_live + (h_mu - h_live).detach()

    def __enter__(self) -> MuseLayerResidualResetHook:
        self._handle = self._module.register_forward_hook(self._hook)
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._sampler_hidden = None


def check_step0_grad_cosine_gate(
    grad_trainer_ref: torch.Tensor,
    grad_sampler_aligned: torch.Tensor,
    *,
    min_cosine: float = 0.90,
) -> dict[str, Any]:
    """Tufa Labs step-0 TIM gate: allow FP8 rollout decoding strictly iff ``cos(g_ref, g_aligned) >= 0.90``."""
    g1 = grad_trainer_ref.detach().float().reshape(-1)
    g2 = grad_sampler_aligned.detach().float().reshape(-1)
    if g1.shape != g2.shape or g1.numel() == 0:
        raise ValueError(f"Gradient tensors must be non-empty with identical shapes, got {g1.shape} vs {g2.shape}")
    if not (torch.all(torch.isfinite(g1)) and torch.all(torch.isfinite(g2))):
        raise ValueError("Gradient tensors contain NaN or Inf.")
    n1 = float(torch.linalg.vector_norm(g1).item())
    n2 = float(torch.linalg.vector_norm(g2).item())
    if n1 <= 1e-18 or n2 <= 1e-18:
        cos_val = 0.0
    else:
        cos_val = float(torch.dot(g1, g2).item() / (n1 * n2))
        cos_val = max(-1.0, min(1.0, cos_val))
    return {
        "grad_cosine": round(cos_val, 6),
        "min_cosine": float(min_cosine),
        "fp8_allowed": bool(cos_val >= min_cosine),
        "recommended_precision": "fp8_with_l26_reset" if cos_val >= min_cosine else "matched_bf16",
    }


# --------------------------------------------------------------------------- DongyunZou Paired A->B / B->A Serving


def compute_paired_serving_receipts(
    latencies_ab_sec: list[float],
    latencies_ba_sec: list[float],
    tokens_a: list[int],
    tokens_b: list[int],
    solved_a: list[int],
    solved_b: list[int],
    *,
    dflash_acceptance_a: float | None = None,
    dflash_acceptance_b: float | None = None,
) -> dict[str, Any]:
    """Order-debiased A->B / B->A vLLM serving efficiency receipt (tokens/solve, tok/s, latency ratio, DFlash alpha)."""
    n = len(tokens_a)
    if not (len(tokens_b) == len(solved_a) == len(solved_b) == n) or n == 0:
        raise ValueError("All per-item token and solved arrays must be non-empty with equal length.")
    if not (latencies_ab_sec and latencies_ba_sec):
        raise ValueError("Both A->B and B->A latency traces are required to cancel thermal/cache warm-up drift.")
    tot_tok_a = int(sum(tokens_a))
    tot_tok_b = int(sum(tokens_b))
    tot_sol_a = int(sum(solved_a))
    tot_sol_b = int(sum(solved_b))
    mean_lat_all = 0.5 * (float(np.mean(latencies_ab_sec)) + float(np.mean(latencies_ba_sec)))
    tok_per_solve_a = float(tot_tok_a) / max(1, tot_sol_a)
    tok_per_solve_b = float(tot_tok_b) / max(1, tot_sol_b)
    # Power-aware ABBA interleaving (MiniMax-M4 Sec. 3.3.4): when latencies_ab=[A1, B1] and latencies_ba=[B2, A2],
    # base=(A1+A2)/2 and cand=(B1+B2)/2 cancel arbitrary linear thermal/frequency drift d(t)=c0+c1*t identically!
    abba_exact = len(latencies_ab_sec) == 2 and len(latencies_ba_sec) == 2
    base_lat = 0.5 * (float(latencies_ab_sec[0]) + float(latencies_ba_sec[1])) if abba_exact else None
    cand_lat = 0.5 * (float(latencies_ab_sec[1]) + float(latencies_ba_sec[0])) if abba_exact else None
    lat_ratio = (cand_lat / max(base_lat, 1e-9)) if (base_lat is not None and cand_lat is not None) else None
    base_tps = (float(tot_tok_a) / max(base_lat, 1e-9)) if base_lat is not None else None
    cand_tps = (float(tot_tok_b) / max(cand_lat, 1e-9)) if cand_lat is not None else None
    tok_a_arr = np.asarray(tokens_a, dtype=np.float64)
    tok_b_arr = np.asarray(tokens_b, dtype=np.float64)
    mean_tok_a = float(np.mean(tok_a_arr))
    mean_tok_b = float(np.mean(tok_b_arr))
    return {
        "n_items": n,
        "base_solved": tot_sol_a,
        "cand_solved": tot_sol_b,
        "base_tokens_per_solve": round(tok_per_solve_a, 2),
        "cand_tokens_per_solve": round(tok_per_solve_b, 2),
        "tokens_per_solve_reduction_pct": round(100.0 * (1.0 - tok_per_solve_b / max(tok_per_solve_a, 1e-9)), 2),
        "base_tok_p50": round(float(np.percentile(tok_a_arr, 50)), 2),
        "base_tok_p90": round(float(np.percentile(tok_a_arr, 90)), 2),
        "base_tok_p99": round(float(np.percentile(tok_a_arr, 99)), 2),
        "cand_tok_p50": round(float(np.percentile(tok_b_arr, 50)), 2),
        "cand_tok_p90": round(float(np.percentile(tok_b_arr, 90)), 2),
        "cand_tok_p99": round(float(np.percentile(tok_b_arr, 99)), 2),
        "straggler_ratio_base": round(float(np.max(tok_a_arr)) / max(mean_tok_a, 1e-9), 3),
        "straggler_ratio_cand": round(float(np.max(tok_b_arr)) / max(mean_tok_b, 1e-9), 3),
        "order_debiased_mean_latency_sec": round(mean_lat_all, 4),
        "abba_drift_cancelled": abba_exact,
        "base_order_debiased_latency_sec": round(base_lat, 4) if base_lat is not None else None,
        "cand_order_debiased_latency_sec": round(cand_lat, 4) if cand_lat is not None else None,
        "latency_ratio_cand_over_base": round(lat_ratio, 4) if lat_ratio is not None else None,
        "base_tok_per_sec": round(base_tps, 2) if base_tps is not None else None,
        "cand_tok_per_sec": round(cand_tps, 2) if cand_tps is not None else None,
        "dflash_acceptance_base": dflash_acceptance_a,
        "dflash_acceptance_cand": dflash_acceptance_b,
        "dflash_preserved": (
            None
            if (dflash_acceptance_a is None or dflash_acceptance_b is None)
            else bool(dflash_acceptance_b >= dflash_acceptance_a - 0.02)
        ),
    }


# --------------------------------------------------------------------------- Concurrent vLLM Rollout Client


def _vllm_request_n(
    vllm_url: str,
    model_name: str,
    prompt_text: str,
    *,
    n: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    timeout: float = 300.0,
) -> list[str]:
    endpoint = vllm_url.rstrip("/") + "/v1/completions"
    payload = {
        "model": model_name,
        "prompt": prompt_text,
        "n": int(n),
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "seed": int(seed),
        "skip_special_tokens": False,
    }
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(4):
        req = urllib.request.Request(endpoint, data=data, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choices = sorted(body["choices"], key=lambda c: int(c.get("index", 0)))
            return [str(c.get("text", "")) for c in choices]
        except (urllib.error.HTTPError, urllib.error.URLError):
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    return []


def run_two_probe_dapo_rollouts(
    prompts_jsonl: Path,
    *,
    vllm_url: str,
    vllm_model: str,
    output_grpo_jsonl: Path,
    output_sdpo_queue_jsonl: Path | None = None,
    g_probe: int = 2,
    g_full: int = 8,
    concurrency: int = 64,
    temperature: float = 0.8,
    top_p: float = 0.95,
    seed: int = 2026,
) -> dict[str, Any]:
    """Execute 2-probe DAPO dynamic sampling over a vLLM continuous-batching endpoint and write curated GRPO groups."""
    with prompts_jsonl.open("r", encoding="utf-8") as fh:
        rows = [json.loads(ln) for ln in fh if ln.strip()]
    if not rows:
        raise ValueError(f"Empty prompt file: {prompts_jsonl}")

    def _sample_row(row: dict[str, Any], n_gen: int, row_seed: int) -> list[tuple[str, float, str]]:
        effort = str(row.get("effort") or "medium")
        max_tok = MUSE_EFFORT_BUDGETS.get(effort, 1536)
        raws = _vllm_request_n(
            vllm_url,
            vllm_model,
            str(row["problem"]),
            n=n_gen,
            max_tokens=max_tok,
            temperature=temperature,
            top_p=top_p,
            seed=row_seed,
        )
        scored: list[tuple[str, float, str]] = []
        for raw in raws:
            reasoning, content = parse_muse_generation(raw)
            rew, diag = verify_v8_completion(row, reasoning, content or raw)
            scored.append((raw, rew, diag))
        return scored

    workers = max(1, min(int(concurrency), 256))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        probe_results = list(pool.map(lambda pair: _sample_row(pair[1], g_probe, seed + pair[0]), enumerate(rows)))
        probe_rewards = [[r for _t, r, _d in res] for res in probe_results]
        mixed_idx, _all_pass, hard_fail_idx, stats = plan_two_probe_dapo(probe_rewards, g_full=g_full)
        rem = g_full - g_probe
        extra_map: dict[int, list[tuple[str, float, str]]] = {}
        if mixed_idx and rem > 0:
            extras = list(pool.map(lambda i: _sample_row(rows[i], rem, seed + 100_000 + i), mixed_idx))
            extra_map = dict(zip(mixed_idx, extras, strict=True))

    grpo_groups: list[dict[str, Any]] = []
    for idx in mixed_idx:
        row = rows[idx]
        full_rollouts = probe_results[idx] + extra_map.get(idx, [])
        grpo_groups.append(
            {
                "id": row.get("id", f"row_{idx}"),
                "domain": row.get("domain", "general"),
                "effort": row.get("effort", "medium"),
                "prompt": [{"role": "user", "content": str(row["problem"])}],
                "completions": [t for t, _r, _d in full_rollouts],
                "rewards": [r for _t, r, _d in full_rollouts],
                "diagnostics": [d for _t, _r, d in full_rollouts],
            }
        )
    output_grpo_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_grpo_jsonl.write_text(
        "\n".join(json.dumps(g, ensure_ascii=False) for g in grpo_groups) + ("\n" if grpo_groups else ""),
        encoding="utf-8",
    )

    if output_sdpo_queue_jsonl is not None:
        sdpo_rows: list[dict[str, Any]] = []
        for idx in hard_fail_idx:
            row = rows[idx]
            diag = probe_results[idx][0][2] if probe_results[idx] else "TaskError: failed probe."
            sdpo_rows.append(
                {
                    "id": row.get("id", f"row_{idx}"),
                    "domain": row.get("domain", "general"),
                    "problem": str(row["problem"]),
                    "diagnostic": diag,
                    "cf_sdpo_teacher_prompt": format_cf_sdpo_teacher_prompt(
                        str(row["problem"]), diag, forbidden_answer=str(row.get("answer") or "")
                    ),
                }
            )
        output_sdpo_queue_jsonl.parent.mkdir(parents=True, exist_ok=True)
        output_sdpo_queue_jsonl.write_text(
            "\n".join(json.dumps(s, ensure_ascii=False) for s in sdpo_rows) + ("\n" if sdpo_rows else ""),
            encoding="utf-8",
        )
    return {
        "grpo_groups_written": len(grpo_groups),
        "sdpo_hard_queue": len(hard_fail_idx),
        "stats": stats.__dict__,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="High-throughput vLLM B=256 + 2-Probe DAPO dynamic rollout runner.")
    p.add_argument("--prompts_jsonl", required=True)
    p.add_argument("--vllm_url", required=True)
    p.add_argument("--vllm_model", required=True)
    p.add_argument("--output_grpo_jsonl", required=True)
    p.add_argument("--output_sdpo_queue_jsonl", default=None)
    p.add_argument("--g_probe", type=int, default=2)
    p.add_argument("--g_full", type=int, default=8)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--seed", type=int, default=2026)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    rep = run_two_probe_dapo_rollouts(
        Path(args.prompts_jsonl),
        vllm_url=args.vllm_url,
        vllm_model=args.vllm_model,
        output_grpo_jsonl=Path(args.output_grpo_jsonl),
        output_sdpo_queue_jsonl=Path(args.output_sdpo_queue_jsonl) if args.output_sdpo_queue_jsonl else None,
        g_probe=args.g_probe,
        g_full=args.g_full,
        concurrency=args.concurrency,
        seed=args.seed,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
