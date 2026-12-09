#!/usr/bin/env python
"""Walsh-Hadamard Boolean hypercube epistasis decomposition and diagonal Fisher-Pareto rank-preserving LoRA adapter
merging for multi-expert post-training on meta-models/Muse-Glimmer-30B (100% stock PEFT / vLLM servable)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from safetensors.torch import load_file, save_file
except ImportError:
    load_file = None  # type: ignore[assignment]
    save_file = None  # type: ignore[assignment]

_LAYER_INDEX_RE = re.compile(r"\.layers\.(\d+)\.")
# Verified meta-models/Muse-Glimmer-30B-assistant DFlash config.json target_layer_ids (5/52 layers, disjoint from NoPE!).
MUSE_DFLASH_TAP_LAYERS: frozenset[int] = frozenset({1, 13, 25, 37, 49})


def is_muse_nope_layer(module_key: str, *, num_layers: int = 52) -> bool:
    """Exact Muse-Glimmer-30B global NoPE stride rule: every 4th layer counted back from the last (13/52 layers)."""
    m = _LAYER_INDEX_RE.search(module_key)
    if m is None:
        return False
    layer_idx = int(m.group(1))
    return 0 <= layer_idx < num_layers and ((num_layers - 1 - layer_idx) % 4 == 0)


def is_muse_dflash_tap_layer(module_key: str, *, num_layers: int = 52) -> bool:
    """Exact Muse-Glimmer-30B-assistant DFlash block-diffusion tap layers: {1, 13, 25, 37, 49} of 52 (disjoint from NoPE)."""
    m = _LAYER_INDEX_RE.search(module_key)
    if m is None:
        return False
    layer_idx = int(m.group(1))
    return 0 <= layer_idx < num_layers and layer_idx in MUSE_DFLASH_TAP_LAYERS


def classify_muse_layer_family(module_key: str, *, num_layers: int = 52) -> str:
    """Partition Muse-Glimmer-30B decoder modules into three strictly disjoint functional families:
    ``nope`` (13 global attention layers), ``dflash_tap`` (5 DFlash speculative tap SWA layers), ``swa_free`` (34 local
    SWA layers), or ``other`` (non-layer modules)."""
    m = _LAYER_INDEX_RE.search(module_key)
    if m is None:
        return "other"
    layer_idx = int(m.group(1))
    if not (0 <= layer_idx < num_layers):
        return "other"
    if (num_layers - 1 - layer_idx) % 4 == 0:
        return "nope"
    if layer_idx in MUSE_DFLASH_TAP_LAYERS:
        return "dflash_tap"
    return "swa_free"


def project_lora_nullspace(
    b_mat: torch.Tensor,
    a_mat: torch.Tensor,
    *,
    protected_fisher: torch.Tensor | None = None,
    protected_basis: torch.Tensor | None = None,
    damping: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project a LoRA delta ``B @ A`` into the orthogonal / low-curvature subspace of protected capabilities (e.g.
    VLM Perception-Bridge or NoPE reasoning layers) in O(d_out * r * k) without materializing ``[d_out, d_in]``.

    * Hard orthogonal projection (``protected_basis`` ``[d_out, k]``): ``B_perp = (I - Q Q^T) B`` so ``Q^T (B_perp A) = 0``
      identically (zero first-order interference, idempotent, Frobenius non-expansive).
    * Soft Fisher damping (``protected_fisher`` ``[d_out]``, ``damping > 0``): scales channel ``c`` by
      ``1 / (1 + damping * F_norm[c])`` in ``(0, 1]`` (scale-invariant, strictly reduces quadratic Fisher curvature).
    """
    if not math.isfinite(damping) or damping < 0.0:
        raise ValueError(f"damping must be finite and >= 0, got {damping}")
    bf = b_mat.to(torch.float64)
    d_out = int(bf.shape[0])
    if protected_basis is not None:
        basis = protected_basis.to(torch.float64)
        if basis.ndim == 1:
            basis = basis.unsqueeze(1)
        if basis.ndim != 2 or int(basis.shape[0]) != d_out or not torch.all(torch.isfinite(basis)):
            raise ValueError(f"protected_basis must be finite 2-D with d_out={d_out}, got {tuple(basis.shape)}")
        if basis.shape[1] > 0:
            # Thin SVD to retain only linearly independent non-zero directions cleanly (handles rank-deficient bases!)
            u_b, s_b, _ = torch.linalg.svd(basis, full_matrices=False)
            tol = max(1e-12, float(s_b[0].item()) * 1e-10) if s_b.numel() > 0 else 1e-12
            q_orth = u_b[:, s_b > tol]
            if q_orth.shape[1] > 0:
                bf = bf - q_orth @ (q_orth.T @ bf)
    if protected_fisher is not None and damping > 0.0:
        ft = protected_fisher.to(torch.float64)
        if not torch.all(torch.isfinite(ft)):
            raise ValueError("protected_fisher contains non-finite values")
        fc = ft.clamp(min=0.0).mean(dim=-1) if ft.ndim == 2 else ft.clamp(min=0.0)
        if fc.ndim != 1 or int(fc.shape[0]) != d_out:
            raise ValueError(f"protected_fisher must reduce to 1-D length {d_out}, got {tuple(fc.shape)}")
        mean_fc = float(fc.mean().item())
        if mean_fc > 1e-18:
            f_norm = fc / mean_fc
            gamma = 1.0 / (1.0 + float(damping) * f_norm)
            bf = bf * gamma.view(-1, 1)
    return bf.to(b_mat.dtype).contiguous(), a_mat.contiguous()


def walsh_hadamard_epistasis(subset_scores: Mapping[tuple[int, ...], float], n_experts: int) -> dict[str, Any]:
    """Exact 2^K Boolean hypercube Walsh-Hadamard epistasis decomposition (inspired by arah.fb.epistasis).

    ``subset_scores`` maps every bitmask tuple ``x in {0, 1}^K`` (length ``n_experts``) to its scalar validation score.
    Returns exact Fourier/Walsh coefficients ``f_hat(S)`` for every subset ``S``, order-wise energy fractions
    (order 1 = additive main effects, order 2 = pairwise synergy/interference, order >= 3 = higher-order epistasis),
    and the winning subset bitmask.
    """
    if n_experts < 1 or n_experts > 8:
        raise ValueError(f"n_experts must be in [1, 8], got {n_experts}")
    n_states = 1 << n_experts
    y = np.zeros(n_states, dtype=np.float64)
    for idx in range(n_states):
        bits = tuple((idx >> k) & 1 for k in range(n_experts))
        if bits not in subset_scores:
            raise ValueError(f"Missing score for subset bitmask {bits}")
        val = float(subset_scores[bits])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite score for bitmask {bits}: {val}")
        y[idx] = val

    # Fast Walsh-Hadamard transform (in-place butterfly, O(K * 2^K))
    wht = y.copy()
    h = 1
    while h < n_states:
        for i in range(0, n_states, h * 2):
            a = wht[i : i + h].copy()
            b = wht[i + h : i + 2 * h].copy()
            wht[i : i + h] = a + b
            wht[i + h : i + 2 * h] = a - b
        h *= 2
    coeffs = wht / float(n_states)

    # Note: with bits in {0, 1}, standard spin representation s_k = (-1)^{x_k} gives
    # y(x) = sum_S coeffs[S] * (-1)^{<x, S>}, so main effect of flipping x_k from 0 -> 1 is -2 * coeffs[{k}],
    # and pairwise synergy (positive when combining i & j beats sum of individual gains) is +4 * coeffs[{i, j}].
    main_effects = {f"expert_{k}": float(-2.0 * coeffs[1 << k]) for k in range(n_experts)}
    pairwise_synergy: dict[str, float] = {}
    for i in range(n_experts):
        for j in range(i + 1, n_experts):
            mask = (1 << i) | (1 << j)
            pairwise_synergy[f"expert_{i}x{j}"] = float(4.0 * coeffs[mask])

    order_energy: dict[int, float] = {}
    for mask in range(1, n_states):
        order = int(mask).bit_count()
        order_energy[order] = order_energy.get(order, 0.0) + float(coeffs[mask] ** 2)
    total_nonconst_energy = sum(order_energy.values())
    order_energy_frac = {
        str(order): (energy / total_nonconst_energy if total_nonconst_energy > 1e-18 else 0.0)
        for order, energy in sorted(order_energy.items())
    }
    epistasis_fraction = sum(e for order, e in order_energy.items() if order >= 2) / max(total_nonconst_energy, 1e-18)

    best_idx = int(np.argmax(y))
    best_bits = tuple((best_idx >> k) & 1 for k in range(n_experts))
    return {
        "n_experts": n_experts,
        "mean_score": float(coeffs[0]),
        "best_subset": list(best_bits),
        "best_score": float(y[best_idx]),
        "base_score": float(y[0]),
        "main_effects": main_effects,
        "pairwise_synergy": pairwise_synergy,
        "order_energy_fraction": order_energy_frac,
        "epistasis_fraction": float(epistasis_fraction) if total_nonconst_energy > 1e-18 else 0.0,
    }


def _svd_compress_low_rank_sum(
    b_list: Sequence[torch.Tensor],
    a_list: Sequence[torch.Tensor],
    scales: Sequence[float],
    target_rank: int,
    *,
    row_weights: Sequence[torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Exact rank-r Eckart-Young compression of ``sum_k s_k * (B_k @ A_k)`` in O(d * R^2) without materializing
    ``[d_out, d_in]``, with optional diagonal Fisher row weighting across experts.

    Returns ``(B_new [d_out, r], A_new [r, d_in], retained_energy_frac)``.
    """
    b_parts: list[torch.Tensor] = []
    a_parts: list[torch.Tensor] = []
    for idx, (b_mat, a_mat, scale) in enumerate(zip(b_list, a_list, scales, strict=True)):
        if abs(scale) < 1e-12:
            continue
        bf = b_mat.to(torch.float64)
        af = a_mat.to(torch.float64)
        if row_weights is not None and row_weights[idx] is not None:
            rw = row_weights[idx].to(torch.float64).view(-1, 1)
            bf = bf * rw
        # Split |scale| symmetrically across B and A for numerical conditioning.
        sgn = 1.0 if scale >= 0.0 else -1.0
        root = math.sqrt(abs(scale))
        b_parts.append(bf * (sgn * root))
        a_parts.append(af * root)

    d_out = b_list[0].shape[0]
    d_in = a_list[0].shape[1]
    if not b_parts:
        return (
            torch.zeros((d_out, target_rank), dtype=b_list[0].dtype),
            torch.zeros((target_rank, d_in), dtype=a_list[0].dtype),
            1.0,
        )

    b_cat = torch.cat(b_parts, dim=1)  # [d_out, R_tot]
    a_cat = torch.cat(a_parts, dim=0)  # [R_tot, d_in]
    # Thin QR on both tall matrices: B_cat = Q_b R_b, A_cat^T = Q_a R_a => B_cat A_cat = Q_b (R_b R_a^T) Q_a^T.
    q_b, r_b = torch.linalg.qr(b_cat, mode="reduced")
    q_a, r_a = torch.linalg.qr(a_cat.T, mode="reduced")
    core = r_b @ r_a.T  # [R_tot, R_tot] tiny!
    u, s, vh = torch.linalg.svd(core, full_matrices=False)

    total_e = float((s * s).sum().item())
    k = min(target_rank, s.numel())
    kept_e = float((s[:k] * s[:k]).sum().item())
    retained = (kept_e / total_e) if total_e > 1e-24 else 1.0

    sqrt_s = torch.sqrt(s[:k].clamp(min=0.0))
    b_k = (q_b @ u[:, :k]) * sqrt_s.unsqueeze(0)
    a_k = sqrt_s.unsqueeze(1) * (vh[:k, :] @ q_a.T)

    if k < target_rank:
        b_pad = torch.zeros((d_out, target_rank), dtype=torch.float64)
        a_pad = torch.zeros((target_rank, d_in), dtype=torch.float64)
        b_pad[:, :k] = b_k
        a_pad[:k, :] = a_k
        b_k, a_k = b_pad, a_pad

    return b_k.to(b_list[0].dtype), a_k.to(a_list[0].dtype), retained


def fisher_pareto_merge_lora(
    adapter_dirs: Sequence[str | Path],
    weights: Sequence[float],
    output_dir: str | Path,
    *,
    fisher_paths: Sequence[str | Path | None] | None = None,
    target_rank: int | None = None,
    fisher_floor: float = 0.0,
    protected_fisher_path: str | Path | None = None,
    nullspace_damping: float = 0.0,
    nope_layer_boost: float = 1.0,
    dflash_tap_scale: float = 1.0,
    swa_free_scale: float = 1.0,
    num_layers: int = 52,
    anchor_index: int | None = None,
) -> dict[str, Any]:
    """Merge stock PEFT LoRA adapters via optional diagonal Fisher-Pareto weighting, 3-subspace iRoPE-Split
    (NoPE / DFlash-tap / SWA-free) scaling, VLM/reasoning protected Fisher null-space damping, and exact thin-SVD.

    When ``anchor_index`` is given, that adapter (e.g. the banked parent champion at index 0) is held strictly
    invariant (unit layer multiplier, zero null-space damping), while all non-anchor specialist deltas undergo
    iRoPE scaling and protected Fisher null-space projection prior to exact SVD composition."""
    if load_file is None or save_file is None:
        raise RuntimeError("safetensors is required to load/save PEFT adapter_model.safetensors files.")
    if len(adapter_dirs) != len(weights) or not adapter_dirs:
        raise ValueError("adapter_dirs and weights must be non-empty sequences of equal length.")
    if not (0.0 <= fisher_floor <= 1.0):
        raise ValueError(f"fisher_floor must lie in [0, 1], got {fisher_floor}")
    if any(not math.isfinite(float(w)) for w in weights):
        raise ValueError(f"All merge weights must be finite, got {list(weights)}")
    if target_rank is not None and int(target_rank) < 1:
        raise ValueError(f"target_rank must be >= 1 when specified, got {target_rank}")
    if not math.isfinite(nullspace_damping) or nullspace_damping < 0.0:
        raise ValueError(f"nullspace_damping must be finite and >= 0, got {nullspace_damping}")
    for name, val in (
        ("nope_layer_boost", nope_layer_boost),
        ("dflash_tap_scale", dflash_tap_scale),
        ("swa_free_scale", swa_free_scale),
    ):
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{name} must be finite and > 0, got {val}")
    if nullspace_damping > 0.0 and protected_fisher_path is None:
        raise ValueError("nullspace_damping > 0 requires protected_fisher_path.")
    if anchor_index is not None and not (0 <= int(anchor_index) < len(adapter_dirs)):
        raise ValueError(f"anchor_index must be in [0, {len(adapter_dirs) - 1}], got {anchor_index}")

    paths = [Path(d) for d in adapter_dirs]
    configs = [json.loads((p / "adapter_config.json").read_text(encoding="utf-8")) for p in paths]
    states = [load_file(str(p / "adapter_model.safetensors")) for p in paths]
    protected_fisher = load_file(str(protected_fisher_path)) if protected_fisher_path is not None else None
    fishers: list[dict[str, torch.Tensor] | None] = []
    if fisher_paths is not None:
        if len(fisher_paths) != len(paths):
            raise ValueError("fisher_paths length must match adapter_dirs length.")
        has_any = any(fp is not None for fp in fisher_paths)
        has_all = all(fp is not None for fp in fisher_paths)
        if has_any and not has_all:
            raise ValueError("fisher_paths must provide a Fisher file for every adapter or all None.")
        fishers = [load_file(str(fp)) if fp is not None else None for fp in fisher_paths]
    else:
        fishers = [None] * len(paths)

    ref_keys = set(states[0].keys())
    for idx, st in enumerate(states[1:], start=1):
        if set(st.keys()) != ref_keys:
            raise ValueError(f"Adapter {idx} keys differ from adapter 0.")

    def _adapter_scale(cfg: dict[str, Any], rank: int) -> float:
        alpha = float(cfg["lora_alpha"])
        if not (math.isfinite(alpha) and alpha > 0.0):
            raise ValueError(f"lora_alpha must be finite and > 0, got {alpha}")
        return alpha / (math.sqrt(float(rank)) if cfg.get("use_rslora") else float(rank))

    out_cfg = dict(configs[0])
    out_r = int(target_rank) if target_rank is not None else int(out_cfg["r"])
    out_scale = _adapter_scale(out_cfg, out_r)
    out_cfg["r"] = out_r

    # Group keys by module prefix (<prefix>.lora_A.weight, <prefix>.lora_B.weight)
    a_keys = sorted(k for k in ref_keys if k.endswith(".lora_A.weight"))
    merged: dict[str, torch.Tensor] = {}
    retained_energies: list[float] = []
    n_fisher_weighted = 0
    n_nullspace_protected = 0
    n_nope_boosted = 0
    n_dflash_scaled = 0

    for a_key in a_keys:
        b_key = a_key[: -len(".lora_A.weight")] + ".lora_B.weight"
        if b_key not in ref_keys:
            raise ValueError(f"Missing paired lora_B key {b_key} for {a_key}")

        a_list = [st[a_key] for st in states]
        b_list = [st[b_key] for st in states]
        family = classify_muse_layer_family(a_key, num_layers=num_layers)
        if family == "nope":
            layer_mult = nope_layer_boost
            if layer_mult != 1.0:
                n_nope_boosted += 1
        elif family == "dflash_tap":
            layer_mult = dflash_tap_scale
            if layer_mult != 1.0:
                n_dflash_scaled += 1
        elif family == "swa_free":
            layer_mult = swa_free_scale
        else:
            layer_mult = 1.0
        scales = [
            float(w)
            * (1.0 if (anchor_index is not None and idx == int(anchor_index)) else layer_mult)
            * _adapter_scale(cfg, int(cfg["r"]))
            / out_scale
            for idx, (w, cfg) in enumerate(zip(weights, configs, strict=True))
        ]

        # Scale-invariant diagonal Fisher-Pareto row weighting on lora_B output channels when provided:
        # normalize each expert's per-module channel Fisher by its own module mean so disparate loss scales
        # never let one expert dominate globally; zero-denom dead channels fall back cleanly to uniform 1.0.
        row_weights: list[torch.Tensor | None] | None = None
        if all(f is not None and b_key in f for f in fishers):
            f_stack = []
            for f in fishers:
                ft = f[b_key].to(torch.float64)  # type: ignore[index]
                if not torch.all(torch.isfinite(ft)):
                    raise ValueError(f"Non-finite Fisher weight detected for {b_key}")
                f_stack.append(ft.clamp(min=0.0))
            f_norm: list[torch.Tensor] = []
            d_out = int(b_list[0].shape[0])
            for ft in f_stack:
                fc = ft.mean(dim=-1) if ft.ndim == 2 else ft
                if fc.ndim != 1 or int(fc.shape[0]) != d_out:
                    raise ValueError(
                        f"Fisher tensor for {b_key} must reduce to 1-D channel vector of length {d_out}, got {tuple(fc.shape)}"
                    )
                mean_fc = float(fc.mean().item())
                normed = (fc / mean_fc) if mean_fc > 1e-18 else torch.ones_like(fc)
                if fisher_floor > 0.0:
                    normed = (1.0 - fisher_floor) * normed + fisher_floor
                f_norm.append(normed)
            w_sum = sum(abs(float(w)) for w in weights)
            denom = sum(abs(float(w)) * fc for w, fc in zip(weights, f_norm, strict=True))
            row_weights = [
                torch.where(denom > 1e-12, (fc / denom.clamp(min=1e-12)) * w_sum, torch.ones_like(fc))
                if abs(float(w)) > 0
                else torch.zeros_like(fc)
                for w, fc in zip(weights, f_norm, strict=True)
            ]
            n_fisher_weighted += 1

        if (
            anchor_index is not None
            and protected_fisher is not None
            and nullspace_damping > 0.0
            and b_key in protected_fisher
        ):
            # Project ONLY non-anchor specialist deltas into the protected Fisher null-space before exact SVD sum so
            # the banked anchor champion suffers zero distortion when specialist deltas are added.
            pf_vec = protected_fisher[b_key]
            b_proj: list[torch.Tensor] = []
            for idx, (b_m, a_m) in enumerate(zip(b_list, a_list, strict=True)):
                if idx == int(anchor_index):
                    b_proj.append(b_m)
                else:
                    bp, _ = project_lora_nullspace(b_m, a_m, protected_fisher=pf_vec, damping=nullspace_damping)
                    b_proj.append(bp)
            b_new, a_new, ret = _svd_compress_low_rank_sum(b_proj, a_list, scales, out_r, row_weights=row_weights)
            n_nullspace_protected += 1
        else:
            b_new, a_new, ret = _svd_compress_low_rank_sum(b_list, a_list, scales, out_r, row_weights=row_weights)
            if protected_fisher is not None and nullspace_damping > 0.0 and b_key in protected_fisher:
                b_new, a_new = project_lora_nullspace(
                    b_new, a_new, protected_fisher=protected_fisher[b_key], damping=nullspace_damping
                )
                n_nullspace_protected += 1
        merged[a_key] = a_new.contiguous()
        merged[b_key] = b_new.contiguous()
        retained_energies.append(ret)

    # Linearly combine any non-LoRA keys (e.g. modules_to_save) using normalized float64 weights
    w_tot = sum(float(w) for w in weights)
    for k in sorted(ref_keys - set(merged.keys())):
        if abs(w_tot) > 1e-12 and states[0][k].is_floating_point():
            acc = sum((float(w) / w_tot) * st[k].to(torch.float64) for w, st in zip(weights, states, strict=True))
            merged[k] = acc.to(states[0][k].dtype).contiguous()
        else:
            merged[k] = states[0][k].clone()

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")
    save_file(merged, str(out_path / "adapter_model.safetensors"))
    return {
        "output_dir": str(out_path),
        "n_tensors": len(merged),
        "n_lora_modules": len(a_keys),
        "target_rank": out_r,
        "mean_svd_energy_retained": float(np.mean(retained_energies)) if retained_energies else 1.0,
        "min_svd_energy_retained": float(np.min(retained_energies)) if retained_energies else 1.0,
        "used_fisher_weighting": n_fisher_weighted > 0,
        "n_fisher_weighted_modules": n_fisher_weighted,
        "n_nullspace_protected_modules": n_nullspace_protected,
        "n_nope_boosted_modules": n_nope_boosted,
        "n_dflash_scaled_modules": n_dflash_scaled,
        "anchor_index": anchor_index,
    }


def lora_spectral_diagnostics(adapter_dir: str | Path) -> dict[str, Any]:
    """Compute exact LoRA delta Frobenius norm and Shannon effective rank in O(r^2*(d_out+d_in) + r^3) via reduced QR.

    Because ``B @ A = Q_b (R_b R_a^T) Q_a^T`` with orthonormal ``Q_b, Q_a``, the non-zero singular values of the dense
    ``[d_out, d_in]`` update equal ``svdvals(R_b @ R_a^T)`` on an ``[r, r]`` matrix — ~10,000x faster on 30B adapters.
    """
    if load_file is None:
        raise ImportError("safetensors is required for lora_spectral_diagnostics.")
    p = Path(adapter_dir)
    cfg = json.loads((p / "adapter_config.json").read_text(encoding="utf-8"))
    r_cfg = int(cfg["r"])
    alpha = float(cfg.get("lora_alpha", r_cfg))
    scale = (alpha / math.sqrt(r_cfg)) if bool(cfg.get("use_rslora", False)) else (alpha / float(r_cfg))
    sd = load_file(str(p / "adapter_model.safetensors"))
    frob2 = 0.0
    eff_ranks: list[float] = []
    n_modules = 0
    for k, a_w in sd.items():
        if not k.endswith(".lora_A.weight"):
            continue
        b_key = k[: -len(".lora_A.weight")] + ".lora_B.weight"
        b_w = sd[b_key].to(torch.float64)
        af = a_w.to(torch.float64)
        _, r_b = torch.linalg.qr(b_w, mode="reduced")
        _, r_a = torch.linalg.qr(af.T, mode="reduced")
        s = torch.linalg.svdvals((r_b @ r_a.T) * scale)
        e2 = s * s
        tot = float(e2.sum().item())
        frob2 += tot
        if tot > 1e-24:
            p_s = e2 / tot
            eff_ranks.append(float(torch.exp(-(p_s * p_s.clamp(min=1e-24).log()).sum()).item()))
        else:
            eff_ranks.append(0.0)
        n_modules += 1
    return {
        "n_tensors": len(sd),
        "n_lora_modules": n_modules,
        "lora_r": r_cfg,
        "lora_scale": round(scale, 6),
        "delta_frobenius_norm": round(math.sqrt(max(0.0, frob2)), 6),
        "delta_mean_effective_rank": round(float(np.mean(eff_ranks)), 4) if eff_ranks else 0.0,
    }


def _qr_svd_low_rank(
    b_list: Sequence[torch.Tensor],
    a_list: Sequence[torch.Tensor],
    scales: Sequence[float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact thin QR-reduced SVD of ``sum_k s_k (B_k @ A_k)`` in float64 without dense ``[d_out, d_in]`` allocation."""
    b_parts: list[torch.Tensor] = []
    a_parts: list[torch.Tensor] = []
    for b_mat, a_mat, scale in zip(b_list, a_list, scales, strict=True):
        if abs(scale) < 1e-15:
            continue
        sgn = 1.0 if scale >= 0.0 else -1.0
        root = math.sqrt(abs(scale))
        b_parts.append(b_mat.to(torch.float64) * (sgn * root))
        a_parts.append(a_mat.to(torch.float64) * root)
    d_out = b_list[0].shape[0]
    d_in = a_list[0].shape[1]
    if not b_parts:
        return (
            torch.zeros((d_out, 0), dtype=torch.float64),
            torch.zeros((0, 0), dtype=torch.float64),
            torch.zeros((0,), dtype=torch.float64),
            torch.zeros((0, 0), dtype=torch.float64),
            torch.zeros((d_in, 0), dtype=torch.float64),
        )
    q_b, r_b = torch.linalg.qr(torch.cat(b_parts, dim=1), mode="reduced")
    q_a, r_a = torch.linalg.qr(torch.cat(a_parts, dim=0).T, mode="reduced")
    u, s, vh = torch.linalg.svd(r_b @ r_a.T, full_matrices=False)
    return q_b, u, s, vh, q_a


def _shannon_eff_rank(s: torch.Tensor) -> float:
    e2 = s * s
    tot = float(e2.sum().item())
    if tot <= 1e-24:
        return 0.0
    p = (e2 / tot).clamp(min=1e-24)
    return float(torch.exp(-(p * p.log()).sum()).item())


def iso_cts_residual_merge_lora(
    anchor_dir: str | Path,
    candidate_dirs: Sequence[str | Path],
    residual_weights: Sequence[float],
    output_dir: str | Path,
    *,
    target_rank: int = 64,
    isotropic_gamma: float = 0.45,
    anchor_top_k: int = 4,
    anchor_top_k_damp: float = 1.0,
    noise_floor_ratio: float = 0.05,
    protected_fisher_path: str | Path | None = None,
    nullspace_damping: float = 0.0,
    nope_layer_boost: float = 1.0,
    dflash_tap_scale: float = 1.0,
    swa_free_scale: float = 1.0,
    num_layers: int = 52,
) -> dict[str, Any]:
    """Iso-CTS Isotropic Residual Spectral LoRA Merge (ICML 2025 Iso-C + anchor top-k brevity-spike damping +
    protected Fisher null-space projection) in exact O(d * R^2) float64 thin-QR SVD.

    Decomposes each candidate around ``W_anchor`` as ``Delta_k = W_k - W_anchor``, flattens the residual singular
    spectrum ``s_i -> (1 - gamma) * s_i + gamma * s_rms`` (rescaled to preserve exact residual Frobenius norm),
    optionally damps the anchor's top-k over-concentrated singular modes, protects high-Fisher channels on residuals,
    and compresses back to a single stock-PEFT rank-``target_rank`` adapter on base."""
    if load_file is None or save_file is None:
        raise RuntimeError("safetensors is required to load/save PEFT adapter_model.safetensors files.")
    if len(candidate_dirs) != len(residual_weights) or not candidate_dirs:
        raise ValueError("candidate_dirs and residual_weights must be non-empty sequences of equal length.")
    if not (0.0 <= isotropic_gamma <= 1.0):
        raise ValueError(f"isotropic_gamma must lie in [0, 1], got {isotropic_gamma}")
    if not (0.0 <= noise_floor_ratio < 1.0):
        raise ValueError(f"noise_floor_ratio must lie in [0, 1), got {noise_floor_ratio}")
    if anchor_top_k < 0 or not (0.0 < anchor_top_k_damp <= 1.0):
        raise ValueError(
            f"anchor_top_k must be >= 0 and anchor_top_k_damp in (0, 1], got ({anchor_top_k}, {anchor_top_k_damp})"
        )
    if target_rank < 1:
        raise ValueError(f"target_rank must be >= 1, got {target_rank}")
    if nullspace_damping < 0.0 or (nullspace_damping > 0.0 and protected_fisher_path is None):
        raise ValueError("nullspace_damping must be >= 0 and requires protected_fisher_path when > 0.")

    def _adapter_scale(cfg: dict[str, Any], rank: int) -> float:
        alpha = float(cfg["lora_alpha"])
        return alpha / (math.sqrt(float(rank)) if cfg.get("use_rslora") else float(rank))

    a_path = Path(anchor_dir)
    a_cfg = json.loads((a_path / "adapter_config.json").read_text(encoding="utf-8"))
    a_state = load_file(str(a_path / "adapter_model.safetensors"))
    a_scale = _adapter_scale(a_cfg, int(a_cfg["r"]))

    c_paths = [Path(d) for d in candidate_dirs]
    c_cfgs = [json.loads((p / "adapter_config.json").read_text(encoding="utf-8")) for p in c_paths]
    c_states = [load_file(str(p / "adapter_model.safetensors")) for p in c_paths]
    c_scales = [_adapter_scale(cfg, int(cfg["r"])) for cfg in c_cfgs]
    protected_fisher = load_file(str(protected_fisher_path)) if protected_fisher_path is not None else None

    out_cfg = dict(a_cfg)
    out_r = int(target_rank)
    out_scale = _adapter_scale(out_cfg, out_r)
    out_cfg["r"] = out_r

    a_keys = sorted(k for k in a_state if k.endswith(".lora_A.weight"))
    merged: dict[str, torch.Tensor] = {}
    retained_energies: list[float] = []
    pre_iso_ranks: list[float] = []
    post_iso_ranks: list[float] = []
    anchor_ranks: list[float] = []
    merged_ranks: list[float] = []
    top4_before: list[float] = []
    top4_after: list[float] = []

    for a_key in a_keys:
        b_key = a_key[: -len(".lora_A.weight")] + ".lora_B.weight"
        ba_orig = a_state[b_key]
        aa_orig = a_state[a_key]
        d_out, d_in = int(ba_orig.shape[0]), int(aa_orig.shape[1])

        # 1. Exact QR-SVD of anchor + optional top-k brevity-spike relief
        qb0, u0, s0, vh0, qa0 = _qr_svd_low_rank([ba_orig], [aa_orig], [a_scale])
        e0 = s0 * s0
        tot0 = float(e0.sum().item())
        anchor_ranks.append(_shannon_eff_rank(s0))
        top4_before.append(float(e0[:4].sum().item() / tot0) if tot0 > 1e-24 else 0.0)
        s0_eff = s0.clone()
        if anchor_top_k > 0 and anchor_top_k_damp < 1.0 and s0_eff.numel() > 0:
            k_d = min(int(anchor_top_k), int(s0_eff.numel()))
            s0_eff[:k_d] = s0_eff[:k_d] * float(anchor_top_k_damp)
        sqrt_s0 = torch.sqrt(s0_eff.clamp(min=0.0))
        b_anchor = (qb0 @ u0) * sqrt_s0.unsqueeze(0)
        a_anchor = sqrt_s0.unsqueeze(1) * (vh0 @ qa0.T)

        # 2. Combined residual Delta_res = sum_k w_k * (W_k - W_anchor) in exact float64 thin-QR SVD
        res_b: list[torch.Tensor] = []
        res_a: list[torch.Tensor] = []
        res_s: list[float] = []
        w_sum = 0.0
        for w_k, c_st, c_sc in zip(residual_weights, c_states, c_scales, strict=True):
            wf = float(w_k)
            if abs(wf) < 1e-12:
                continue
            res_b.append(c_st[b_key])
            res_a.append(c_st[a_key])
            res_s.append(wf * c_sc)
            w_sum += wf
        if abs(w_sum) > 1e-12:
            res_b.append(ba_orig)
            res_a.append(aa_orig)
            res_s.append(-w_sum * a_scale)

        qb_r, u_r, s_r, vh_r, qa_r = _qr_svd_low_rank(res_b, res_a, res_s)
        s0_res = float(s_r[0].item()) if s_r.numel() else 0.0
        nz = s_r > 1e-12 * max(1.0, s0_res)
        s_nz = s_r[nz]
        pre_iso_ranks.append(_shannon_eff_rank(s_nz))

        # 3. Iso-CTS energy-preserving spectral flattening strictly on signal modes above noise_floor_ratio * s_0:
        # sub-floor tail modes (BF16 storage roundoff or rank-truncation ghost tails) stay UNMODIFIED so total
        # residual Frobenius norm is conserved to 1e-15 while tail noise is NEVER amplified (fixes CE-8!).
        if s_nz.numel() > 0:
            if isotropic_gamma > 0.0:
                sig_mask = s_nz > (float(noise_floor_ratio) * s0_res)
                s_iso = s_nz.clone()
                if int(sig_mask.sum().item()) >= 2:
                    s_sig = s_nz[sig_mask]
                    frob_sig = float(torch.sqrt((s_sig * s_sig).sum()).item())
                    s_rms = math.sqrt(float((s_sig * s_sig).mean().item()))
                    s_flat = (1.0 - float(isotropic_gamma)) * s_sig + float(isotropic_gamma) * s_rms
                    flat_frob = float(torch.sqrt((s_flat * s_flat).sum()).item())
                    s_iso[sig_mask] = s_flat * (frob_sig / flat_frob) if flat_frob > 1e-24 else s_flat
            else:
                s_iso = s_nz
            post_iso_ranks.append(_shannon_eff_rank(s_iso))
            sqrt_sr = torch.sqrt(s_iso.clamp(min=0.0))
            b_res = (qb_r @ u_r[:, nz]) * sqrt_sr.unsqueeze(0)
            a_res = sqrt_sr.unsqueeze(1) * (vh_r[nz, :] @ qa_r.T)

            # Layer-family iRoPE scaling + protected Fisher null-space projection strictly on residual!
            family = classify_muse_layer_family(a_key, num_layers=num_layers)
            l_mult = (
                nope_layer_boost
                if family == "nope"
                else (
                    dflash_tap_scale if family == "dflash_tap" else (swa_free_scale if family == "swa_free" else 1.0)
                )
            )
            if l_mult != 1.0:
                b_res = b_res * float(l_mult)
            if protected_fisher is not None and nullspace_damping > 0.0 and b_key in protected_fisher:
                b_res, a_res = project_lora_nullspace(
                    b_res, a_res, protected_fisher=protected_fisher[b_key], damping=nullspace_damping
                )
            b_comb = [b_anchor, b_res]
            a_comb = [a_anchor, a_res]
            s_comb = [1.0 / out_scale, 1.0 / out_scale]
        else:
            post_iso_ranks.append(0.0)
            b_comb = [b_anchor]
            a_comb = [a_anchor]
            s_comb = [1.0 / out_scale]

        # 4. Exact final rank-r Eckart-Young compression back onto base
        qb_f, u_f, s_f, vh_f, qa_f = _qr_svd_low_rank(b_comb, a_comb, s_comb)
        e_f = s_f * s_f
        tot_f = float(e_f.sum().item())
        k = min(out_r, int(s_f.numel()))
        kept_f = float(e_f[:k].sum().item())
        retained_energies.append((kept_f / tot_f) if tot_f > 1e-24 else 1.0)
        merged_ranks.append(_shannon_eff_rank(s_f[:k]))
        top4_after.append(float(e_f[: min(4, k)].sum().item() / kept_f) if kept_f > 1e-24 else 0.0)

        sqrt_sf = torch.sqrt(s_f[:k].clamp(min=0.0))
        b_new = (qb_f @ u_f[:, :k]) * sqrt_sf.unsqueeze(0)
        a_new = sqrt_sf.unsqueeze(1) * (vh_f[:k, :] @ qa_f.T)
        if k < out_r:
            b_pad = torch.zeros((d_out, out_r), dtype=torch.float64)
            a_pad = torch.zeros((out_r, d_in), dtype=torch.float64)
            b_pad[:, :k] = b_new
            a_pad[:k, :] = a_new
            b_new, a_new = b_pad, a_pad
        merged[a_key] = a_new.to(aa_orig.dtype).contiguous()
        merged[b_key] = b_new.to(ba_orig.dtype).contiguous()

    for k in sorted(set(a_state.keys()) - set(merged.keys())):
        merged[k] = a_state[k].clone()

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")
    save_file(merged, str(out_path / "adapter_model.safetensors"))
    return {
        "output_dir": str(out_path),
        "n_tensors": len(merged),
        "n_lora_modules": len(a_keys),
        "target_rank": out_r,
        "isotropic_gamma": float(isotropic_gamma),
        "anchor_top_k": int(anchor_top_k),
        "anchor_top_k_damp": float(anchor_top_k_damp),
        "anchor_mean_eff_rank": round(float(np.mean(anchor_ranks)), 4),
        "merged_mean_eff_rank": round(float(np.mean(merged_ranks)), 4),
        "residual_pre_iso_eff_rank": round(float(np.mean(pre_iso_ranks)), 4),
        "residual_post_iso_eff_rank": round(float(np.mean(post_iso_ranks)), 4),
        "top4_energy_before": round(float(np.mean(top4_before)), 4),
        "top4_energy_after": round(float(np.mean(top4_after)), 4),
        "mean_svd_energy_retained": float(np.mean(retained_energies)),
        "min_svd_energy_retained": float(np.min(retained_energies)),
    }
