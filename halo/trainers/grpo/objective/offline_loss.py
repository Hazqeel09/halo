"""The offline-GRPO objective, pure tensor math. The reduction splits because one denominator spans the optimizer step:
:func:`offline_loss_numerator` is row-local, :func:`offline_loss_normalizer` reads batch metadata alone."""

from __future__ import annotations

from typing import get_args

import torch

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.distributed.context_parallel.config import CPConfig
from halo.distributed.context_parallel.sequence_chunks import cp_sum_rows
from halo.trainers.grpo.objective.logratio import clamp_ref_logps

# From the config's own Literal annotations, so these dispatches and the parse-time gate cannot drift.
LOSS_TYPES: tuple[str, ...] = get_args(OfflineGRPOConfig.__annotations__["loss_type"])
PG_FORMULATIONS: tuple[str, ...] = get_args(OfflineGRPOConfig.__annotations__["policy_gradient_formulation"])


def clamp_negative_advantage_logps(
    token_logps: torch.Tensor, advantages: torch.Tensor, min_log_prob: float | None
) -> torch.Tensor:
    """Floored on negative-advantage rows. Below the floor the clamp passes no gradient, so such a row stops pushing a
    token it already rates that unlikely further toward zero probability."""
    if min_log_prob is None:
        return token_logps
    return torch.where((advantages < 0).unsqueeze(1), token_logps.clamp(min=min_log_prob), token_logps)


@torch.no_grad()
def fork_entropy_credit_weights(
    entropies: torch.Tensor,
    mask: torch.Tensor,
    *,
    quantile: float,
    boost: float,
) -> torch.Tensor:
    """Zero-host-sync vectorized per-token credit weights ``[B, T]`` boosting high-entropy decision forks (mean-1 per row)."""
    active = mask.to(torch.bool)
    weights = active.to(torch.float32)
    if boost <= 0.0 or active.size(1) == 0:
        return weights
    ent = entropies.detach().float()
    n_active = active.sum(dim=1)  # [B], stays strictly on device (no GPU->CPU host sync!)
    t_len = active.size(1)
    # Sort active entropies descending while pushing masked tokens to -inf so active values occupy cols 0..n_active-1.
    masked_desc = torch.where(active, ent, torch.full_like(ent, float("-inf")))
    sorted_desc, _ = torch.sort(masked_desc, dim=1, descending=True)
    # Exact linear-interpolation quantile matching torch.quantile(row_h, quantile) on ascending order:
    # ascending rank r = quantile * (n_active - 1) corresponds to descending index d = (n_active - 1) - r.
    max_idx = (n_active - 1).clamp(min=0)
    desc_pos = max_idx.to(torch.float32) * (1.0 - float(quantile))
    lo_idx = desc_pos.floor().to(torch.long).clamp(0, t_len - 1)
    hi_idx = desc_pos.ceil().to(torch.long).clamp(0, t_len - 1)
    frac = (desc_pos - lo_idx.to(torch.float32)).unsqueeze(1)
    v_lo = sorted_desc.gather(1, lo_idx.unsqueeze(1))
    v_hi = sorted_desc.gather(1, hi_idx.unsqueeze(1))
    # Guard (-inf) - (-inf) = NaN on 0-active-token rows where lo_idx == hi_idx == 0.
    thr = torch.where(lo_idx.unsqueeze(1) == hi_idx.unsqueeze(1), v_lo, v_lo + frac * (v_hi - v_lo))
    row_min = sorted_desc.gather(1, max_idx.unsqueeze(1))  # [B, 1], smallest active entropy in row
    use_strict = thr <= row_min
    is_fork = active & torch.where(use_strict, ent > thr, ent >= thr)
    w_raw = torch.where(is_fork, torch.full_like(weights, 1.0 + float(boost)), weights)
    mean_w = (w_raw * weights).sum(dim=1, keepdim=True) / n_active.clamp(min=1).to(torch.float32).unsqueeze(1)
    norm_w = torch.where(active, w_raw / mean_w.clamp(min=1e-9), torch.zeros_like(w_raw))
    has_two = (n_active >= 2).unsqueeze(1)
    return torch.where(has_two, norm_w, weights)


@torch.no_grad()
def dr_fork_credit_weights(
    rejected_mask: torch.Tensor,
    mask: torch.Tensor,
    *,
    boost: float,
    entropies: torch.Tensor | None = None,
    quantile: float = 0.0,
    entropy_mix: float = 0.5,
) -> torch.Tensor:
    """Zero-host-sync vectorized IFS-Fork credit weights ``[B, T]`` combining DFlash drafter rejections with optional
    top-quantile token entropy while strictly conserving per-row active mean 1.0 and row sum ``eff_len``."""
    active = mask.to(torch.bool)
    weights = active.to(torch.float32)
    if boost <= 0.0 or active.size(1) == 0:
        return weights
    rej = rejected_mask.to(torch.bool) & active
    n_active = active.sum(dim=1)
    n_rej = rej.sum(dim=1)
    # Only boost rows with strict interior rejection contrast (0 < n_rej < n_active); otherwise fall back cleanly.
    has_contrast = ((n_rej > 0) & (n_rej < n_active)).unsqueeze(1)
    w_raw = torch.where(rej, torch.full_like(weights, 1.0 + float(boost)), weights)
    mean_w = (w_raw * weights).sum(dim=1, keepdim=True) / n_active.clamp(min=1).to(torch.float32).unsqueeze(1)
    dr_w = torch.where(has_contrast & active, w_raw / mean_w.clamp(min=1e-9), weights)
    if entropies is None or quantile <= 0.0:
        return dr_w
    mix = float(min(max(entropy_mix, 0.0), 1.0))
    ent_w = fork_entropy_credit_weights(entropies, active, quantile=quantile, boost=boost)
    # Convex combination of two exact mean-1 active vectors preserves exact mean 1.0 and exact sum eff_len.
    return torch.where(active, (1.0 - mix) * dr_w + mix * ent_w, torch.zeros_like(dr_w))


@torch.no_grad()
def pg_token_weights(
    completion_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    advantages: torch.Tensor,
    entropies: torch.Tensor | None,
    *,
    fork_entropy_quantile: float = 0.0,
    fork_entropy_boost: float = 1.0,
    stop_ids: torch.Tensor | None = None,
    dr_fork_mask: torch.Tensor | None = None,
    dr_fork_entropy_mix: float = 0.5,
) -> torch.Tensor | None:
    """Combined per-token PG weights: excludes negative-row stop tokens BEFORE mean-1 fork-entropy or DFlash-rejection
    normalization so active non-stop tokens preserve exact mean 1.0 and exact row sum equal to ``eff_len``."""
    exclude_eos = stop_ids is not None and stop_ids.numel() > 0
    use_dr_fork = dr_fork_mask is not None and fork_entropy_boost > 0.0
    if fork_entropy_quantile <= 0.0 and not exclude_eos and not use_dr_fork:
        return None
    effective_mask = completion_mask.to(torch.bool)
    if exclude_eos:
        neg_stop = (advantages < 0).unsqueeze(1) & torch.isin(completion_ids, stop_ids)
        effective_mask = effective_mask & ~neg_stop
    if use_dr_fork:
        return dr_fork_credit_weights(
            dr_fork_mask,
            effective_mask,
            boost=fork_entropy_boost,
            entropies=entropies,
            quantile=fork_entropy_quantile,
            entropy_mix=dr_fork_entropy_mix,
        )
    if fork_entropy_quantile > 0.0 and entropies is not None:
        return fork_entropy_credit_weights(
            entropies, effective_mask, quantile=fork_entropy_quantile, boost=fork_entropy_boost
        )
    return effective_mask.to(torch.float32)


@torch.no_grad()
def mopd_clipped_token_advantages(
    expert_logps: torch.Tensor,
    rollout_logps: torch.Tensor,
    mask: torch.Tensor,
    *,
    clip_low: float = 2.0,
    clip_high: float = 2.0,
    max_horizon_tokens: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MiniMax-M4 Sec. 6.3 (Eqs. 32-33 & Staged Horizon Expansion) clipped sampled-token MOPD advantages.

    Computes ``A_t = clip(log pi_E(y_t|x,y_<t) - log pi_roll(y_t|x,y_<t), -clip_low, clip_high)`` without centering
    or variance normalization, and zeros drifted tail positions beyond ``max_horizon_tokens`` during prefix stages.
    """
    if clip_low <= 0.0 or clip_high <= 0.0:
        raise ValueError(f"clip_low and clip_high must be > 0, got ({clip_low}, {clip_high})")
    active = mask.to(torch.bool)
    if max_horizon_tokens is not None:
        if max_horizon_tokens < 1:
            raise ValueError(f"max_horizon_tokens must be >= 1, got {max_horizon_tokens}")
        pos = torch.arange(active.size(1), device=active.device).unsqueeze(0)
        active = active & (pos < int(max_horizon_tokens))
    delta = (expert_logps.detach() - rollout_logps.detach()).float()
    adv = delta.clamp(min=-float(clip_low), max=float(clip_high))
    return torch.where(active, adv, torch.zeros_like(adv)), active


def mopd_cispo_loss(
    policy_logps: torch.Tensor,
    rollout_logps: torch.Tensor,
    expert_logps: torch.Tensor,
    mask: torch.Tensor,
    *,
    is_clip: float = 2.0,
    is_clip_low: float | None = None,
    adv_clip_low: float = 2.0,
    adv_clip_high: float = 2.0,
    max_horizon_tokens: int | None = None,
    min_log_prob: float | None = None,
    error_localized_quantile: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """MiniMax-M4 Sec. 6.3 Eq. 34 sampled-token Multi-Teacher On-Policy Distillation (MOPD) CISPO loss with optional
    ROSD error-localized divergence-span gating and negative-advantage log-prob flooring.

    Optimizes ``-(1 / sum(m)) * sum(m * sg[clip(exp(log pi - log pi_roll), is_clip_low, is_clip)] * A_t * log pi)``
    without differentiating through the IS weight, eliminating 202K-vocab logit materialization. When
    ``error_localized_quantile in (0, 1)``, restricts gradient flow strictly to high-divergence fork tokens where
    ``|log pi_E - log pi_roll|`` sits at or above that per-row quantile, keeping valid prefixes intact. When
    ``min_log_prob < 0``, floors ``policy_logps`` on negative-advantage tokens to prevent log-prob collapse."""
    if is_clip <= 0.0:
        raise ValueError(f"is_clip must be > 0, got {is_clip}")
    if is_clip_low is not None and (is_clip_low < 0.0 or is_clip_low > is_clip):
        raise ValueError(f"is_clip_low must lie in [0, is_clip], got {is_clip_low}")
    if min_log_prob is not None and min_log_prob >= 0.0:
        raise ValueError(f"min_log_prob must be < 0, got {min_log_prob}")
    if not (0.0 <= error_localized_quantile < 1.0):
        raise ValueError(f"error_localized_quantile must lie in [0, 1), got {error_localized_quantile}")
    adv, active = mopd_clipped_token_advantages(
        expert_logps,
        rollout_logps,
        mask,
        clip_low=adv_clip_low,
        clip_high=adv_clip_high,
        max_horizon_tokens=max_horizon_tokens,
    )
    if error_localized_quantile > 0.0 and active.size(1) > 0:
        with torch.no_grad():
            abs_gap = (expert_logps.detach() - rollout_logps.detach()).float().abs()
            n_act = active.sum(dim=1)
            t_len = active.size(1)
            masked_desc = torch.where(active, abs_gap, torch.full_like(abs_gap, float("-inf")))
            sorted_desc, _ = torch.sort(masked_desc, dim=1, descending=True)
            max_idx = (n_act - 1).clamp(min=0)
            desc_pos = max_idx.to(torch.float32) * (1.0 - float(error_localized_quantile))
            lo_idx = desc_pos.floor().to(torch.long).clamp(0, t_len - 1)
            hi_idx = desc_pos.ceil().to(torch.long).clamp(0, t_len - 1)
            frac = (desc_pos - lo_idx.to(torch.float32)).unsqueeze(1)
            v_lo = sorted_desc.gather(1, lo_idx.unsqueeze(1))
            v_hi = sorted_desc.gather(1, hi_idx.unsqueeze(1))
            thr = torch.where(lo_idx.unsqueeze(1) == hi_idx.unsqueeze(1), v_lo, v_lo + frac * (v_hi - v_lo))
            row_min = sorted_desc.gather(1, max_idx.unsqueeze(1))
            use_strict = thr <= row_min
            is_div = active & torch.where(use_strict, abs_gap > thr, abs_gap >= thr)
            has_two = (n_act >= 2).unsqueeze(1)
            active = torch.where(has_two, is_div, active)
    with torch.no_grad():
        log_ratio = (policy_logps.detach() - rollout_logps.detach()).float().clamp(min=-20.0, max=20.0)
        is_weight = torch.exp(log_ratio).clamp(
            min=0.0 if is_clip_low is None else float(is_clip_low), max=float(is_clip)
        )
    eff_logps = policy_logps.float()
    if min_log_prob is not None:
        eff_logps = torch.where(adv < 0.0, eff_logps.clamp(min=float(min_log_prob)), eff_logps)
    active_f = active.to(torch.float32)
    denom = active_f.sum().clamp(min=1.0)
    per_tok = -(is_weight * adv * eff_logps) * active_f
    loss = per_tok.sum() / denom
    mean_gap = ((expert_logps.detach() - rollout_logps.detach()).float() * active_f).sum() / denom
    metrics = {
        "mopd_mean_logprob_gap": mean_gap.detach(),
        "mopd_active_tokens": active_f.sum().detach(),
        "mopd_clipped_adv_mean": (adv * active_f).sum().detach() / denom,
    }
    return loss, metrics


def offline_token_objective(
    token_logps: torch.Tensor,
    token_logps_unclamped: torch.Tensor,
    advantages: torch.Tensor,
    *,
    policy_gradient_formulation: str,
    beta: float = 0.0,
    ref_logps: torch.Tensor | None = None,
    ref_logps_unclamped: torch.Tensor | None = None,
    pg_token_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """``prob_weighted`` L = -(π·A) weights high-prob tokens more; ``reinforce`` L = -(log π·A) is uniform.
    ``clamp_ref_logps`` takes the detached policy log-probs, since a grad-carrying ceiling would zero the KL gradient
    on every clamped token."""
    weights = torch.exp(token_logps) if policy_gradient_formulation == "prob_weighted" else token_logps
    pg_loss = -(weights * advantages.unsqueeze(1))
    if pg_token_weights is not None:
        pg_loss = pg_loss * pg_token_weights.to(pg_loss.dtype)
    per_token_loss = pg_loss
    sample_values = {"logps": token_logps, "logps_unclamped": token_logps_unclamped, "pg_objective": -pg_loss}
    if beta != 0.0:
        ref_logps, _ = clamp_ref_logps(ref_logps, token_logps.detach())
        per_token_kl = torch.exp(ref_logps - token_logps) - (ref_logps - token_logps) - 1
        per_token_loss = per_token_loss + beta * per_token_kl
        sample_values |= {"kl": per_token_kl, "ref_logps": ref_logps, "ref_logps_unclamped": ref_logps_unclamped}
    return per_token_loss, sample_values


def _complete_row_token_counts(
    supervised_mask: torch.Tensor, row_token_counts: torch.Tensor | None, cp_config: CPConfig | None
) -> torch.Tensor:
    """Each row's supervised-token count in fp32: ``row_token_counts`` when given, else the mask's own,
    which a CP shard holds only part of."""
    if row_token_counts is not None:
        if row_token_counts.shape != supervised_mask.shape[:1]:
            raise ValueError("Offline loss needs one supervised-token count per token row")
        return row_token_counts.float()
    if cp_config is not None and cp_config.cp_size > 1:
        raise ValueError("A CP shard's mask holds part of each row: pass the complete row_token_counts")
    return supervised_mask.sum(dim=1, dtype=torch.float32)


def offline_loss_numerator(
    per_token_loss: torch.Tensor,
    supervised_mask: torch.Tensor,
    group_sizes: torch.Tensor,
    *,
    loss_type: str,
    row_token_counts: torch.Tensor | None = None,
    cp_config: CPConfig | None = None,
) -> torch.Tensor:
    """Summed over supervised tokens, each row weighted ``1/group_size`` so groups of different sizes count about
    equally; ``grpo`` first averages each row over its own tokens. Row-local, so pipeline microbatch numerators sum to
    the batch's."""
    if per_token_loss.shape != supervised_mask.shape or per_token_loss.shape[0] != group_sizes.numel():
        raise ValueError("Offline loss needs one supervision mask and group size per token row")
    group_weights = 1.0 / group_sizes.float()
    weighted = per_token_loss * group_weights.unsqueeze(1) * supervised_mask
    if loss_type == "grpo":
        rows = cp_sum_rows(weighted.sum(dim=1, dtype=torch.float32), cp_config)
        counts = _complete_row_token_counts(supervised_mask, row_token_counts, cp_config)
        return (rows / counts.clamp(min=1)).sum()
    return cp_sum_rows(weighted.sum(), cp_config)


def offline_loss_normalizer(
    token_counts: torch.Tensor | None, group_sizes: torch.Tensor, *, loss_type: str, max_completion_length: int | None
) -> torch.Tensor:
    """``grpo``: the ``1/group_size`` weights' sum; ``dapo``: the weighted completion-token count; ``dr_grpo``: the sum
    times ``max_completion_length``. A raw sum, so the step's ranks and micro-batches can add theirs before
    :func:`resolve_loss_divisor`; group metadata is replicated on CP peers, so no collective runs."""
    group_weights = 1.0 / group_sizes.float()
    if loss_type == "grpo":
        return group_weights.sum()
    if loss_type == "dapo":
        return (token_counts * group_weights).sum()
    if loss_type == "dr_grpo":
        if max_completion_length is None or max_completion_length <= 0:
            raise ValueError("dr_grpo needs a positive max_completion_length")
        return group_weights.sum() * max_completion_length
    # A fallthrough would substitute another loss type's denominator instead of failing.
    raise ValueError(f"Unknown loss type: {loss_type!r}. Supported types: {list(LOSS_TYPES)}")


def resolve_loss_divisor(normalizer: torch.Tensor) -> torch.Tensor:
    """``normalizer``, the reduced sum over every row the loss spans, or 1 where it is 0: only ``dapo`` over rows with
    no supervised token sums to 0, and their numerator is 0 too. A weighted token count below 1 is a real one."""
    return torch.where(normalizer == 0, torch.ones_like(normalizer), normalizer)


def offline_loss(
    per_token_loss: torch.Tensor,
    supervised_mask: torch.Tensor,
    group_sizes: torch.Tensor,
    *,
    loss_type: str,
    max_completion_length: int | None,
    row_token_counts: torch.Tensor | None = None,
    cp_config: CPConfig | None = None,
    normalizer: torch.Tensor | None = None,
) -> torch.Tensor:
    """A CP token shard passes each row's complete ``row_token_counts``. ``normalizer`` is this micro-batch's share of
    the optimizer step's denominator; without it these rows normalize alone."""
    counts = _complete_row_token_counts(supervised_mask, row_token_counts, cp_config)
    numerator = offline_loss_numerator(
        per_token_loss, supervised_mask, group_sizes, loss_type=loss_type, row_token_counts=counts, cp_config=cp_config
    )
    if normalizer is None:
        normalizer = offline_loss_normalizer(
            counts, group_sizes, loss_type=loss_type, max_completion_length=max_completion_length
        )
    return numerator / resolve_loss_divisor(normalizer)
