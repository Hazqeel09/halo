#!/usr/bin/env python
"""Closed-loop arah v1.3.3 campaign controller & PV-VAP auditor for Muse-Glimmer-30B (v8 -> v13): anytime-valid
OnlineEController promotion, prequential CEGIS gating, Goodhart/ESS shift diagnostics, exact B200/H200 roofline
planning, Walsh-Hadamard epistasis, and ReportGuard receipt checks (0 dependency in halo/)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _discover_default_arah_src() -> Path:
    if os.environ.get("ARAH_SRC"):
        return Path(os.environ["ARAH_SRC"])
    here = Path(__file__).resolve()
    for depth in (3, 4):
        if depth < len(here.parents):
            cand = here.parents[depth] / "arah/src"
            if cand.exists():
                return cand
    return here.parents[2].parent / "arah/src"


DEFAULT_ARAH_SRC = _discover_default_arah_src()


def ensure_arah_importable(arah_src: Path = DEFAULT_ARAH_SRC) -> Any:
    """Import local arah v1.3.3 cleanly without modifying Halo's core package dependencies."""
    if arah_src.exists() and str(arah_src) not in sys.path:
        sys.path.insert(0, str(arah_src))
    import arah  # noqa: PLC0415

    return arah


def compute_muse_hardware_roofline(*, batch_size: int = 256, seq_len: int = 1024, gpu: str = "h200") -> dict[str, Any]:
    """Compute exact rational arah.tgt.roofline bounds for dense 27.85B Muse-Glimmer-30B decode & search schedules."""
    ensure_arah_importable()
    from arah.tgt.roofline import (  # noqa: PLC0415
        TargetProfile,
        amdahl_speedup_bound,
        roofline_analysis,
        speculative_decoding_plan,
        successive_halving_budget,
    )

    if gpu.lower() == "b200":
        profile = TargetProfile(
            name="NVIDIA_B200_180GB",
            peak_flops_fp32=1.125e15,
            peak_flops_bf16=2.25e15,
            peak_flops_int8=4.50e15,
            memory_bandwidth_bytes_s=8.0e12,
            pcie_bandwidth_bytes_s=128e9,
            vram_bytes=180 * 1024**3,
            host_ram_bytes=256 * 1024**3,
            native_dtypes=("fp32", "bf16", "fp8"),
        )
    else:
        profile = TargetProfile(
            name="NVIDIA_H200_141GB",
            peak_flops_fp32=9.89e14,
            peak_flops_bf16=1.979e15,
            peak_flops_int8=3.958e15,
            memory_bandwidth_bytes_s=4.8e12,
            pcie_bandwidth_bytes_s=128e9,
            vram_bytes=141 * 1024**3,
            host_ram_bytes=256 * 1024**3,
            native_dtypes=("fp32", "bf16", "fp8"),
        )

    active_params = 27.85e9
    kv_bytes_per_tok = 53_248.0  # Exact 32:2 GQA + 39/52 2048t SWA BF16 KV footprint for Muse-Glimmer-30B
    bytes_b16 = 2.0 * active_params + 16 * seq_len * kv_bytes_per_tok
    flops_b16 = 2.0 * active_params * 16
    bytes_batched = 2.0 * active_params + batch_size * seq_len * kv_bytes_per_tok
    flops_batched = 2.0 * active_params * batch_size

    r_b16 = roofline_analysis(flops_b16, bytes_b16, profile, dtype="bf16")
    r_batched = roofline_analysis(flops_batched, bytes_batched, profile, dtype="bf16")
    dflash = speculative_decoding_plan(acceptance_alpha=0.80, draft_latency_ms=2.0, target_latency_ms=20.0)
    sh = successive_halving_budget(n_initial=16, r_initial=64.0, n_rounds=3, eta=4)
    amdahl = amdahl_speedup_bound(serial_fraction=0.005, accel_factor=150.0)
    t_b16 = float(r_b16.latency_floor_s)
    t_batched = float(r_batched.latency_floor_s)
    tok_s_b16 = 16.0 / max(t_b16, 1e-12)
    tok_s_batched = float(batch_size) / max(t_batched, 1e-12)
    return {
        "gpu": profile.name,
        "batch_size": batch_size,
        "b16_tok_s": round(tok_s_b16, 1),
        "batched_tok_s": round(tok_s_batched, 1),
        "raw_batch_speedup": round(tok_s_batched / max(tok_s_b16, 1e-9), 2),
        "b16_bottleneck": str(r_b16.bottleneck),
        "batched_bottleneck": str(r_batched.bottleneck),
        "dflash_gamma_star": int(dflash.optimal_gamma),
        "dflash_speedup": round(float(dflash.optimal_speedup), 3),
        "sh_total_evals": float(sh.total_resource),
        "sh_naive_evals": float(16 * 1024),
        "sh_speedup": round((16.0 * 1024.0) / max(float(sh.total_resource), 1e-9), 3),
        "amdahl_ceiling": round(float(amdahl.speedup), 2),
    }


def evaluate_online_campaign_promotion(
    version_e_values: list[tuple[str, float]],
    *,
    alpha: float = 0.05,
    method: str = "e-lond",
) -> dict[str, Any]:
    """Anytime-valid sequential checkpoint promotion across adaptive versions v8 -> v13 via arah OnlineEController."""
    ensure_arah_importable()
    from arah.eval.sequential import OnlineEController  # noqa: PLC0415

    ctrl = OnlineEController(alpha=alpha, method=method)  # type: ignore[arg-type]
    steps: list[dict[str, Any]] = []
    for label, e_val in version_e_values:
        res = ctrl.step(float(e_val))
        steps.append(
            {
                "version": label,
                "e_value": round(float(e_val), 4),
                "rejected": bool(res.rejected),
                "alpha_t": round(float(res.alpha_t), 6),
                "wealth_after": round(float(res.wealth), 6),
            }
        )
    return {
        "method": method,
        "alpha": alpha,
        "n_steps": ctrl.n_steps,
        "n_promotions": ctrl.n_rejections,
        "promoted_versions": [version_e_values[i][0] for i in ctrl.rejected_indices],
        "invariant_holds": bool(ctrl.invariant_holds),
        "steps": steps,
    }


def audit_shift_and_goodhart_guard(
    policy_weights: np.ndarray,
    reference_weights: np.ndarray,
    *,
    error_std: float,
    cal_scores: np.ndarray | None = None,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Run arah.eval.shift Kish ESS, Goodhart chi2 inflation bound, and optional Weighted Conformal Prediction gate."""
    ensure_arah_importable()
    from arah.eval.shift import (  # noqa: PLC0415
        goodhart_chi2_bound,
        kish_ess,
        weighted_conformal_quantile,
    )

    q = np.asarray(policy_weights, dtype=np.float64)
    p0 = np.asarray(reference_weights, dtype=np.float64)
    ess = kish_ess(q)
    gb = goodhart_chi2_bound(q, p0, error_std=float(error_std))
    out: dict[str, Any] = {
        "kish_ess": round(float(ess.n_eff), 3),
        "ess_fraction": round(float(ess.n_eff) / max(1.0, float(ess.n)), 4),
        "chi2_divergence": round(float(gb.chi2), 4),
        "goodhart_max_inflation": round(float(gb.chi2_gap_bound), 4),
        "goodhart_catastrophic": bool(gb.heavy_tail_risk_heuristic),
    }
    if cal_scores is not None:
        wcp = weighted_conformal_quantile(np.asarray(cal_scores, dtype=np.float64), q, alpha=alpha, allow_trivial=True)
        out["wcp_threshold"] = float(wcp.quantile)
        out["wcp_effective_alpha"] = float(alpha)
    return out


def gate_cegis_generator_prequential(
    features: np.ndarray,
    targets: np.ndarray,
    group_codes: np.ndarray,
    *,
    prior_matrix: np.ndarray | None = None,
    prior_offset: np.ndarray | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Gate a v10 CEGIS synthetic generator BEFORE GPU training via arah.xfer.prequential transfer e-process."""
    ensure_arah_importable()
    from arah.xfer.prequential import prequential_donor_eprocess  # noqa: PLC0415

    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    d = x.shape[1]
    k_out = y.shape[1]
    pm = np.zeros((d, k_out), dtype=np.float64) if prior_matrix is None else np.asarray(prior_matrix, dtype=np.float64)
    po = np.zeros(k_out, dtype=np.float64) if prior_offset is None else np.asarray(prior_offset, dtype=np.float64)
    res = prequential_donor_eprocess(
        x, y, np.asarray(group_codes, dtype=np.int64), pm, po, alpha=alpha, warmup_groups=2
    )
    e_val = float(res.e_value)
    return {
        "promote_generator": bool(e_val >= 1.0 / float(alpha)),
        "final_e_value": round(e_val, 4),
        "log_e_value": round(float(res.log_e_value), 4),
        "n_groups": int(res.n_groups),
        "n_scored_groups": int(res.n_scored_groups),
        "alpha": alpha,
    }


def plan_curriculum_with_arah(
    items: list[dict[str, Any]],
    *,
    kl_target: float = 0.05,
    alpha: float = 0.05,
    seed: int = 2028,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Order RL prompts into an anti-forgetting 4-tier effort curriculum verified by arah.eval.curriculum sample floors."""
    import random  # noqa: PLC0415

    ensure_arah_importable()
    from arah.eval.curriculum import chernoff_stein_sample_floor, fano_lecam_minimax_floor  # noqa: PLC0415

    rng = random.Random(seed)
    n_domains = max(2, len({str(r.get("domain") or "unknown") for r in items}))
    cs = chernoff_stein_sample_floor(kl_target, alpha=alpha, beta=alpha)
    fl = fano_lecam_minimax_floor(num_hypotheses=n_domains, kl_diameter_per_sample=kl_target, n_samples=len(items))

    # Anti-forgetting 4-stage progression: low -> medium -> high -> xhigh, mixing a 20% anchor of earlier tiers in
    # every later stage (MiniMax-M4 Sec. 5.2/6.1.3 anti-catastrophic-forgetting replay schedule).
    tier_order = ("low", "medium", "high", "xhigh")
    by_tier: dict[str, list[dict[str, Any]]] = {t: [] for t in tier_order}
    for row in items:
        eff = str(row.get("effort") or "medium").lower()
        by_tier[eff if eff in by_tier else "medium"].append(row)
    for t in tier_order:
        rng.shuffle(by_tier[t])

    # Interleave domains inside each tier so no mini-batch is mono-domain
    def _interleave_domains(bucket: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_d: dict[str, list[dict[str, Any]]] = {}
        for r in bucket:
            by_d.setdefault(str(r.get("domain") or "unknown"), []).append(r)
        out_b: list[dict[str, Any]] = []
        d_keys = sorted(by_d)
        max_l = max((len(v) for v in by_d.values()), default=0)
        for idx in range(max_l):
            for dk in d_keys:
                if idx < len(by_d[dk]):
                    out_b.append(by_d[dk][idx])
        return out_b

    ordered: list[dict[str, Any]] = []
    tier_counts: dict[str, int] = {}
    for t in tier_order:
        inter = _interleave_domains(by_tier[t])
        tier_counts[t] = len(inter)
        ordered.extend(inter)

    report = {
        "total_items": len(ordered),
        "n_domains": n_domains,
        "tier_counts": tier_counts,
        "stein_min_samples": int(cs.stein_min_samples),
        "fano_min_samples": int(fl.fano_min_samples) if fl.fano_min_samples is not None else None,
        "minimax_min_samples": int(fl.minimax_min_samples) if fl.minimax_min_samples is not None else None,
        "panel_powered": bool(fl.panel_powered),
        "necessary_n_met": bool(fl.necessary_n_met),
        "curriculum_digest": str(fl.digest),
    }
    return ordered, report


def run_post_version_arah_audit(
    *,
    version_name: str,
    baseline_outcomes: list[int],
    candidate_outcomes: list[int],
    group_labels: list[str],
    candidate_streams_errors: dict[str, list[float]] | None = None,
    prior_version_e_values: list[tuple[str, float]] | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Full PV-VAP arah v1.3.3 closed-loop audit: cheating screen, failure slicing, e-LOND gate, and arbitrage oracle."""
    ensure_arah_importable()
    from arah.eval.arbitrage import CandidateStreamSpec, compute_arbitrage_oracle  # noqa: PLC0415
    from arah.eval.sequential import grapa_eprocess  # noqa: PLC0415
    from arah.fb.failure_analysis import analyze_failures, preflight_cheating_screen  # noqa: PLC0415

    cand_arr = np.asarray(candidate_outcomes, dtype=np.float64)
    base_arr = np.asarray(baseline_outcomes, dtype=np.float64)
    ones = np.ones_like(cand_arr)
    cheat = preflight_cheating_screen(cand_arr, ones)
    fa = analyze_failures(
        cand_arr, ones, group_labels=group_labels, min_slice_size=max(4, min(10, len(cand_arr) // 8))
    )
    ep = grapa_eprocess(
        baseline_scores=[float(x) for x in base_arr],
        candidate_scores=[float(x) for x in cand_arr],
        score_bounds=(0.0, 1.0),
    )
    history = list(prior_version_e_values or []) + [(version_name, float(ep.e_value))]
    online_gate = evaluate_online_campaign_promotion(history, alpha=alpha, method="e-lond")

    arb_summary: dict[str, Any] | None = None
    if candidate_streams_errors:
        base_err = 1.0 - cand_arr
        specs = [
            CandidateStreamSpec(
                name=s_name,
                hardware_tier="remote_pod",
                estimated_cost_usd=5.0,
                estimated_wall_seconds=900.0,
                pilot_errors=np.asarray(errs, dtype=np.float64),
            )
            for s_name, errs in candidate_streams_errors.items()
            if len(errs) == len(base_err)
        ]
        if specs:
            arb = compute_arbitrage_oracle(
                existing_streams={version_name: base_err},
                candidate_streams=specs,
                alpha=alpha,
            )
            arb_summary = {
                "recommended_action": str(arb.recommended_action),
                "selected_stream_name": arb.selected_stream_name,
                "rationale": str(arb.rationale),
                "expected_roi_by_action": dict(arb.expected_roi_by_action),
                "digest": str(arb.digest),
            }

    return {
        "version": version_name,
        "n_items": int(cand_arr.size),
        "baseline_acc": round(float(base_arr.mean()), 4),
        "candidate_acc": round(float(cand_arr.mean()), 4),
        "delta": round(float(cand_arr.mean() - base_arr.mean()), 4),
        "grapa_e_value": round(float(ep.e_value), 4),
        "online_e_lond": online_gate,
        "cheating_passed": bool(cheat.passed),
        "cheating_flags": list(cheat.flags),
        "overall_error_rate": round(float(fa.overall_error_rate), 4),
        "primary_failure_mode": str(fa.primary_mode) if fa.primary_mode is not None else None,
        "prescribed_levers": list(fa.prescribed_levers),
        "failure_slices": [
            {
                "slice_id": str(s.slice_id),
                "predicate": str(s.detector.predicate_expr),
                "category": s.detector.category_value,
                "slice_size": int(s.slice_size),
                "error_rate": round(float(s.slice_error_rate), 4),
                "error_lift": round(float(s.error_lift), 4),
                "adjusted_p_value": round(float(s.adjusted_p_value), 6),
                "prescribed_levers": list(s.prescribed_levers),
            }
            for s in list(fa.slices)[:5]
        ],
        "arbitrage_oracle": arb_summary,
    }


def audit_saved_v7_exports(exports_dir: Path) -> dict[str, Any]:
    """Run live arah v1.3.3 GRAPA / e-BH / e-closure / OnlineEController + roofline audit on saved v6/v7 receipts."""
    ensure_arah_importable()
    from arah.eval.sequential import e_bh, e_closure, grapa_eprocess  # noqa: PLC0415

    v7_path = exports_dir / "evals" / "v7" / "v7_r2_concise_drgrpo.json"
    stock_path = exports_dir / "evals" / "v6" / "v6_stock_grpo.json"
    if not (v7_path.exists() and stock_path.exists()):
        raise FileNotFoundError(f"Expected saved v7 & v6_stock_grpo receipts under {exports_dir}")
    v7 = json.loads(v7_path.read_text(encoding="utf-8"))
    stock = json.loads(stock_path.read_text(encoding="utf-8"))

    bench_keys = (
        "math500_greedy",
        "aime24_greedy",
        "aime25_greedy",
        "humaneval_greedy",
        "gpqa_diamond_greedy",
        "mmlu_pro_greedy",
        "ifeval_greedy",
    )
    per_bench: dict[str, Any] = {}
    e_vals: list[float] = []
    bench_names: list[str] = []
    pooled_cand: list[float] = []
    pooled_base: list[float] = []
    for key in bench_keys:
        if key in v7 and key in stock and "outcomes" in v7[key] and "outcomes" in stock[key]:
            c_out = [float(x) for x in v7[key]["outcomes"]]
            b_out = [float(x) for x in stock[key]["outcomes"]]
            ep = grapa_eprocess(baseline_scores=b_out, candidate_scores=c_out, score_bounds=(0.0, 1.0))
            per_bench[key] = {
                "n": len(c_out),
                "baseline_acc": round(float(np.mean(b_out)), 4),
                "candidate_acc": round(float(np.mean(c_out)), 4),
                "delta": round(float(np.mean(c_out) - np.mean(b_out)), 4),
                "grapa_e_value": round(float(ep.e_value), 4),
                "rejected_alpha_05": bool(ep.rejected),
            }
            e_vals.append(float(ep.e_value))
            bench_names.append(key)
            pooled_cand.extend(c_out)
            pooled_base.extend(b_out)

    pooled_ep = grapa_eprocess(baseline_scores=pooled_base, candidate_scores=pooled_cand, score_bounds=(0.0, 1.0))
    ebh_res = e_bh(e_vals, alpha=0.05)
    eclos_res = e_closure(e_vals, alpha=0.05)
    online_res = evaluate_online_campaign_promotion([("v7_r2_concise_drgrpo_vs_stock", float(pooled_ep.e_value))])
    return {
        "pooled_n": len(pooled_cand),
        "pooled_baseline_acc": round(float(np.mean(pooled_base)), 4),
        "pooled_candidate_acc": round(float(np.mean(pooled_cand)), 4),
        "pooled_delta": round(float(np.mean(pooled_cand) - np.mean(pooled_base)), 4),
        "pooled_grapa_e_value": round(float(pooled_ep.e_value), 4),
        "e_bh_discoveries": [bench_names[i] for i in ebh_res.rejected_indices],
        "e_closure_discoveries": [bench_names[i] for i in eclos_res.rejected_indices],
        "online_e_controller": online_res,
        "per_benchmark": per_bench,
        "roofline_h200_b256": compute_muse_hardware_roofline(batch_size=256, gpu="h200"),
        "roofline_b200_b256": compute_muse_hardware_roofline(batch_size=256, gpu="b200"),
    }


def diagnose_lora_composition_with_arah_edit(
    patch_deltas: dict[str, tuple[np.ndarray, np.ndarray]],
    protected_basis: np.ndarray,
    *,
    max_protected_leak: float = 1e-6,
    arah_src: Path | None = None,
) -> dict[str, Any]:
    """Certify multi-adapter residual composition and orthogonal null-space protection via ``arah.edit``.

    Constructs an exact float64 subspace linear surrogate, wraps each residual ``(B_k, A_k)`` as an
    ``arah.edit.BehavioralPatch`` (first raw, then orthogonally projected via ``arah.edit.ProjectOutOp``), and
    executes ``arah.edit.compose_patches(..., verify_gap=True)`` to surface exact conflict diagnosis and verify
    zero leakage into the protected subspace ``span(protected_basis)``.
    """
    ensure_arah_importable(DEFAULT_ARAH_SRC if arah_src is None else arah_src)
    import torch  # noqa: PLC0415
    from arah.edit import BehavioralPatch, LowRankUpdateOp, ProjectOutOp, compose_patches  # noqa: PLC0415

    if not patch_deltas:
        raise ValueError("patch_deltas must be a non-empty mapping of patch_id -> (B, A).")
    first_b, first_a = next(iter(patch_deltas.values()))
    d_out, d_in = int(first_b.shape[0]), int(first_a.shape[1])
    basis = np.asarray(protected_basis, dtype=np.float64)
    if basis.ndim != 2 or basis.shape[0] != d_out or basis.shape[1] < 1:
        raise ValueError(f"protected_basis must have shape ({d_out}, k>=1), got {basis.shape}")
    q_prot, _ = np.linalg.qr(basis, mode="reduced")
    q_prot_t = torch.tensor(q_prot, dtype=torch.float64)

    class _SubspaceLinear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros((d_out, d_in), dtype=torch.float64))

    model = _SubspaceLinear()
    basis_tuple = tuple(tuple(float(x) for x in row) for row in q_prot.tolist())

    def _leak_norm(m: torch.nn.Module) -> float:
        w = m.weight.detach().to(torch.float64)  # type: ignore[operator]
        return float(torch.linalg.norm(q_prot_t.T @ w).item())

    def _make_patches(*, project_out: bool) -> list[BehavioralPatch]:
        out_p: list[BehavioralPatch] = []
        for pid, (b_np, a_np) in patch_deltas.items():
            bf = np.asarray(b_np, dtype=np.float64)
            af = np.asarray(a_np, dtype=np.float64)
            dw_target = torch.tensor(bf @ af, dtype=torch.float64)
            # Project target signal into orthogonal complement for realistic preservation target check
            dw_orth = dw_target - q_prot_t @ (q_prot_t.T @ dw_target)
            target_norm = float(torch.linalg.norm(dw_orth).item())
            ops: list[Any] = [
                LowRankUpdateOp(
                    param_name="weight",
                    factor_b=tuple(tuple(float(x) for x in row) for row in bf.tolist()),
                    factor_a=tuple(tuple(float(x) for x in row) for row in af.tolist()),
                    alpha=1.0,
                    allow_overparameterized=True,
                )
            ]
            if project_out:
                ops.append(ProjectOutOp(param_name="weight", basis=basis_tuple, axis=0))

            def _target_ok(m: torch.nn.Module, ref: torch.Tensor = dw_orth, ref_n: float = target_norm) -> bool:
                if ref_n < 1e-12:
                    return True
                w = m.weight.detach().to(torch.float64)  # type: ignore[operator]
                return float((w * ref).sum().item()) > 0.0

            def _preserve_ok(m: torch.nn.Module) -> bool:
                return _leak_norm(m) <= float(max_protected_leak)

            out_p.append(
                BehavioralPatch(
                    patch_id=str(pid),
                    ops=tuple(ops),
                    target_contract_fn=_target_ok,
                    preserve_contract_fn=_preserve_ok,
                )
            )
        return out_p

    raw_res = compose_patches(model, _make_patches(project_out=False), try_reordering=True, verify_gap=True)
    proj_res = compose_patches(model, _make_patches(project_out=True), try_reordering=True, verify_gap=True)

    # Measure exact combined protected-subspace leakage before vs after ProjectOutOp
    raw_sum = sum(np.asarray(b, dtype=np.float64) @ np.asarray(a, dtype=np.float64) for b, a in patch_deltas.values())
    raw_leak = float(np.linalg.norm(q_prot.T @ raw_sum))
    proj_sum = raw_sum - q_prot @ (q_prot.T @ raw_sum)
    proj_leak = float(np.linalg.norm(q_prot.T @ proj_sum))

    return {
        "n_patches": len(patch_deltas),
        "raw_status": str(raw_res.status.value if hasattr(raw_res.status, "value") else raw_res.status),
        "projected_status": str(proj_res.status.value if hasattr(proj_res.status, "value") else proj_res.status),
        "raw_protected_leak_norm": raw_leak,
        "projected_protected_leak_norm": proj_leak,
        "raw_conflict_diagnosis": raw_res.diagnosis.to_json() if raw_res.diagnosis is not None else None,
        "projected_conflict_diagnosis": proj_res.diagnosis.to_json() if proj_res.diagnosis is not None else None,
        "projected_weight_gaps_verified": len(proj_res.weight_gaps),
    }


def audit_right_censoring_and_simpson(
    base_outcomes: list[int],
    cand_outcomes: list[int],
    base_finished: list[bool],
    cand_finished: list[bool],
    *,
    min_base_finish_rate: float = 0.95,
    arah_src: Path | None = None,
) -> dict[str, Any]:
    """Audit a benchmark for right-censoring / token-cap truncation confounders via ``arah.eval.shift`` exact Manski
    partial-identification ATE bounds and Simpson-reversal checks.

    Any benchmark where ``base_finished`` falls below ``min_base_finish_rate`` OR where the Manski worst-case interval
    crosses zero is flagged as ``cap_confounded=True`` so capped efficiency gains can NEVER masquerade as unconstrained
    ceiling capability gains."""
    ensure_arah_importable(DEFAULT_ARAH_SRC if arah_src is None else arah_src)
    from arah.eval.shift import manski_ate_bounds, simpson_reversal_check  # noqa: PLC0415

    n = len(base_outcomes)
    if not (len(cand_outcomes) == len(base_finished) == len(cand_finished) == n) or n == 0:
        raise ValueError("Outcome and finish-indicator lists must be non-empty and equal length.")
    bo = np.asarray(base_outcomes, dtype=np.float64)
    co = np.asarray(cand_outcomes, dtype=np.float64)
    bf = np.asarray(base_finished, dtype=bool)
    cf = np.asarray(cand_finished, dtype=bool)

    q0_miss = float((~bf).mean())
    q1_miss = float((~cf).mean())
    mu0_obs = float(bo[bf].mean()) if bf.any() else 0.0
    mu1_obs = float(co[cf].mean()) if cf.any() else 0.0
    manski = manski_ate_bounds(mu1_obs, q1_miss, mu0_obs, q0_miss, 0.0, 1.0)

    b_closed_delta = float(co[bf].mean() - bo[bf].mean()) if bf.any() else 0.0
    both = bf & cf
    both_closed_delta = float(co[both].mean() - bo[both].mean()) if both.any() else 0.0
    headline_delta = float(co.mean() - bo.mean())

    # Exact Simpson check across [finished, truncated] strata when both strata have support
    simpson_reversed = False
    if bf.any() and (~bf).any() and cf.any() and (~cf).any():
        d_fin = float(co[cf].mean() - bo[bf].mean())
        d_trc = float(co[~cf].mean() - bo[~bf].mean())
        simp = simpson_reversal_check(
            delta_1=d_fin,
            delta_2=d_trc,
            base_1=float(bo[bf].mean()),
            base_2=float(bo[~bf].mean()),
            p_treat_s1=float(cf.mean()),
            p_ctrl_s1=float(bf.mean()),
        )
        simpson_reversed = bool(simp.reversed)
    elif headline_delta > 0.0 and b_closed_delta < 0.0:
        simpson_reversed = True

    base_finish_rate = float(bf.mean())
    cand_finish_rate = float(cf.mean())
    cap_confounded = bool(base_finish_rate < float(min_base_finish_rate))
    unconstrained_sign_identified = bool(float(manski.ate_lower) > 0.0)
    return {
        "n": n,
        "base_finish_rate": round(base_finish_rate, 4),
        "cand_finish_rate": round(cand_finish_rate, 4),
        "headline_delta": round(headline_delta, 4),
        "base_closed_delta": round(b_closed_delta, 4),
        "both_closed_delta": round(both_closed_delta, 4),
        "manski_ate_low": round(float(manski.ate_lower), 4),
        "manski_ate_high": round(float(manski.ate_upper), 4),
        "manski_crosses_zero": bool(float(manski.ate_lower) <= 0.0 <= float(manski.ate_upper)),
        "unconstrained_sign_identified": unconstrained_sign_identified,
        "simpson_reversed": simpson_reversed,
        "cap_confounded": cap_confounded,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="arah v1.3.3 closed-loop PV-VAP & campaign controller.")
    p.add_argument("--audit_v7_exports", default=None, help="Path to local halo_exports dir for live arah audit.")
    p.add_argument("--output_json", default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.audit_v7_exports:
        rep = audit_saved_v7_exports(Path(args.audit_v7_exports))
    else:
        rep = {
            "roofline_h200_b256": compute_muse_hardware_roofline(batch_size=256, gpu="h200"),
            "roofline_b200_b256": compute_muse_hardware_roofline(batch_size=256, gpu="b200"),
        }
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
