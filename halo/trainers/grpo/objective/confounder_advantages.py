"""Split-level pooled Chamberlain confounder debiasing and positive-part James-Stein baselines for offline GRPO.

Extracts surface-style confounders from completions, fits one pooled within-prompt ridge regression across all groups,
enforces optional strict outcome dominance, and shrinks noisy small-group baselines via positive-part James-Stein."""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from halo.trainers.grpo.objective.advantages import STD_EPS, compute_group_advantages

_MARKDOWN_RE = re.compile(r"(?:^|\n)\s*(?:#{1,6}\s|[-*+]\s|\d+\.\s)|\*\*[^*\n]+\*\*|```")
_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_MUSE_THINK_RE = re.compile(
    r"(?:<\|start\|>assistant)?\s*to=self<\|message\|>(.*?)(?:<\|eom\|>|<\|eot\|>|$)", re.DOTALL
)
_CONFOUNDER_NAMES = ("log_len", "think_frac", "markdown_density", "repetition_ratio")
_DISCRETE_TIER_CAP = 8
_OUTCOME_GAP_MIN_RATIO = 0.40
_OUTCOME_DOMINANCE_FRACTION = 0.25


@dataclass(frozen=True)
class DebiasDiagnostics:
    """Summary statistics from split-level confounder debiasing and James-Stein shrinkage."""

    n_groups: int
    n_completions: int
    within_dof: int
    confounder_betas: dict[str, float]
    variance_removed_fraction: float
    outcome_tier_gap: float | None
    james_stein_shrinkage: float | None


def _completion_to_text_and_think(completion: Any) -> tuple[str, int]:
    """Flatten string or chat-message completion into ``(full_text, thinking_chars)``."""
    if isinstance(completion, str):
        think_chars = sum(len(m.group(1)) for m in _THINK_TAG_RE.finditer(completion))
        think_chars += sum(len(m.group(1)) for m in _MUSE_THINK_RE.finditer(completion))
        return completion, min(think_chars, len(completion))
    if isinstance(completion, dict):
        content = str(completion.get("content") or "")
        reasoning = str(completion.get("reasoning_content") or "")
        if reasoning:
            return f"{reasoning}\n{content}", len(reasoning)
        return _completion_to_text_and_think(content)
    if isinstance(completion, list):
        parts: list[str] = []
        think_chars = 0
        for item in completion:
            t, r = _completion_to_text_and_think(item)
            parts.append(t)
            think_chars += r
        joined = "\n".join(parts)
        return joined, min(think_chars, len(joined))
    text = str(completion)
    return text, 0


def _trigram_repetition_ratio(text: str) -> float:
    """Fraction of repeated word trigrams in ``[0, 1]``."""
    words = text.lower().split()
    if len(words) < 4:
        return 0.0
    trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    return 1.0 - (len(set(trigrams)) / len(trigrams))


def extract_completion_confounders(completions_by_group: Sequence[Sequence[Any]]) -> list[np.ndarray]:
    """Standardized ``[G_g, 4]`` surface confounder matrices ``(log_len, think_frac, markdown, repetition)``."""
    raw_groups: list[np.ndarray] = []
    for completions in completions_by_group:
        rows = np.zeros((len(completions), len(_CONFOUNDER_NAMES)), dtype=np.float64)
        for i, comp in enumerate(completions):
            text, think_chars = _completion_to_text_and_think(comp)
            n_chars = len(text)
            rows[i, 0] = math.log1p(n_chars)
            rows[i, 1] = (think_chars / n_chars) if n_chars > 0 else 0.0
            rows[i, 2] = (100.0 * len(_MARKDOWN_RE.findall(text)) / max(n_chars, 1)) if n_chars > 0 else 0.0
            rows[i, 3] = _trigram_repetition_ratio(text)
        raw_groups.append(rows)
    if not raw_groups:
        return []
    stacked = np.vstack([g for g in raw_groups if g.shape[0] > 0])
    if stacked.shape[0] == 0:
        return raw_groups
    mean = np.mean(stacked, axis=0)
    std = np.std(stacked, axis=0)
    safe_std = np.where(std > 1e-12, std, 1.0)
    return [(g - mean) / safe_std for g in raw_groups]


def _detect_outcome_tier_gap(rewards_by_group: Sequence[Sequence[float]]) -> float | None:
    """Minimum separation between discrete or bimodal verifier tiers, or ``None`` for smooth continuous scores."""
    flat = np.asarray([r for g in rewards_by_group for r in g], dtype=np.float64)
    if flat.size < 2:
        return None
    unique = np.unique(np.round(flat, decimals=6))
    if unique.size < 2:
        return None
    diffs = np.diff(unique)
    if unique.size <= _DISCRETE_TIER_CAP:
        min_gap = float(np.min(diffs))
        return min_gap if min_gap > 1e-6 else None
    span = float(unique[-1] - unique[0])
    max_gap = float(np.max(diffs))
    if span > 0.0 and max_gap >= _OUTCOME_GAP_MIN_RATIO * span:
        return max_gap
    return None


def fit_chamberlain_confounder_weights(
    rewards_by_group: Sequence[Sequence[float]],
    z_by_group: Sequence[np.ndarray],
    ridge_alpha: float = 1.0,
) -> tuple[np.ndarray, int, float]:
    """Pooled within-prompt fixed-effects ridge ``(Z_tilde^T Z_tilde + alpha I)^-1 Z_tilde^T r_tilde``."""
    z_tilde_parts: list[np.ndarray] = []
    r_tilde_parts: list[np.ndarray] = []
    within_dof = 0
    for rewards, z_mat in zip(rewards_by_group, z_by_group, strict=True):
        g = len(rewards)
        if g < 2:
            continue
        r_arr = np.asarray(rewards, dtype=np.float64)
        z_tilde_parts.append(z_mat - np.mean(z_mat, axis=0, keepdims=True))
        r_tilde_parts.append(r_arr - float(np.mean(r_arr)))
        within_dof += g - 1

    n_feat = len(_CONFOUNDER_NAMES)
    if not z_tilde_parts or within_dof <= n_feat:
        return np.zeros(n_feat, dtype=np.float64), within_dof, 0.0

    z_all = np.vstack(z_tilde_parts)
    r_all = np.concatenate(r_tilde_parts)
    r_var = float(np.dot(r_all, r_all))
    if r_var <= 1e-12:
        return np.zeros(n_feat, dtype=np.float64), within_dof, 0.0

    gram = z_all.T @ z_all
    gram[np.arange(n_feat), np.arange(n_feat)] += float(ridge_alpha)
    beta = np.linalg.solve(gram, z_all.T @ r_all)
    fitted = z_all @ beta
    resid = r_all - fitted
    var_removed = max(0.0, 1.0 - float(np.dot(resid, resid)) / r_var)
    return beta, within_dof, var_removed


def debias_group_rewards(
    rewards_by_group: Sequence[Sequence[float]],
    z_by_group: Sequence[np.ndarray],
    *,
    ridge_alpha: float = 1.0,
    outcome_dominant: bool = True,
) -> tuple[list[list[float]], np.ndarray, int, float, float | None]:
    """Remove pooled within-prompt confounder bias while enforcing strict outcome dominance when tiered."""
    beta, within_dof, var_removed = fit_chamberlain_confounder_weights(
        rewards_by_group, z_by_group, ridge_alpha=ridge_alpha
    )
    tier_gap = _detect_outcome_tier_gap(rewards_by_group) if outcome_dominant else None
    bound = (_OUTCOME_DOMINANCE_FRACTION * tier_gap) if tier_gap is not None else None

    cleaned: list[list[float]] = []
    for rewards, z_mat in zip(rewards_by_group, z_by_group, strict=True):
        r_arr = np.asarray(rewards, dtype=np.float64)
        if len(rewards) < 2:
            cleaned.append(r_arr.tolist())
            continue
        z_tilde = z_mat - np.mean(z_mat, axis=0, keepdims=True)
        delta = -(z_tilde @ beta)
        if bound is not None and bound > 0.0:
            # Smoothly bound per-completion adjustment strictly inside (-0.25*gap, +0.25*gap) so a higher-tier
            # (passing) rollout can never fall below a lower-tier (failing) rollout.
            delta = bound * np.tanh(delta / bound)
        cleaned.append((r_arr + delta).tolist())
    return cleaned, beta, within_dof, var_removed, tier_gap


def compute_james_stein_group_advantages(
    rewards_by_group: Sequence[Sequence[float]],
    *,
    best_completion_emphasis: float | str = 0.0,
) -> tuple[list[list[float]], float]:
    """Positive-part James-Stein empirical-Bayes shrinkage of group baselines across a split."""
    group_arrays = [np.asarray(g, dtype=np.float64) for g in rewards_by_group]
    multi_idx = [i for i, arr in enumerate(group_arrays) if arr.size >= 2]
    if not multi_idx:
        return [np.zeros_like(arr).tolist() for arr in group_arrays], 1.0

    means = np.asarray([float(np.mean(group_arrays[i])) for i in multi_idx], dtype=np.float64)
    variances = np.asarray([float(np.var(group_arrays[i], ddof=1)) for i in multi_idx], dtype=np.float64)
    sizes = np.asarray([float(group_arrays[i].size) for i in multi_idx], dtype=np.float64)

    n_groups = means.size
    grand_mean = float(np.mean(means))
    sigma_b2 = float(np.mean(variances / sizes))
    ss_between = float(np.sum((means - grand_mean) ** 2))
    if n_groups >= 4 and ss_between > 1e-12:
        shrinkage = max(0.0, 1.0 - ((n_groups - 3.0) * sigma_b2) / ss_between)
    else:
        shrinkage = 1.0

    pooled_std = math.sqrt(max(float(np.mean(variances)), 0.0))
    std_floor = max(0.5 * pooled_std, STD_EPS)

    out: list[list[float]] = [np.zeros_like(arr).tolist() for arr in group_arrays]
    for pos, idx in enumerate(multi_idx):
        arr = group_arrays[idx]
        baseline = grand_mean + shrinkage * (float(means[pos]) - grand_mean)
        group_std = math.sqrt(max(float(variances[pos]), 0.0))
        denom = max(group_std, std_floor) + STD_EPS
        adv = (arr - baseline) / denom
        if best_completion_emphasis == "auto":
            pop_std = float(np.std(arr))
            factor = 3.0 + 2.0 * pop_std / (1.0 + pop_std)
        else:
            factor = float(best_completion_emphasis)
        if factor > 1.0:
            adv[arr == np.max(arr)] *= factor
        out[idx] = np.clip(adv, -10.0, 10.0).tolist()
    return out, shrinkage


def score_offline_groups(
    completions_by_group: Sequence[Sequence[Any]],
    rewards_by_group: Sequence[Sequence[float]],
    *,
    advantage_method: str,
    best_completion_emphasis: float | str,
    confounder_debias: bool,
    confounder_ridge_alpha: float,
    confounder_outcome_dominant: bool,
    james_stein_baseline: bool,
) -> tuple[list[list[float]], DebiasDiagnostics]:
    """Compute split-level offline GRPO advantages with optional Chamberlain debiasing and James-Stein shrinkage."""
    for idx, (comps, rews) in enumerate(zip(completions_by_group, rewards_by_group, strict=True)):
        if len(comps) != len(rews):
            raise ValueError(
                f"Offline GRPO row {idx}: {len(comps)} completions but {len(rews)} rewards — each completion needs "
                f"exactly one reward."
            )
        arr = np.asarray(rews, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite reward in completion group {idx}: {rews}")

    working_rewards: list[list[float]] = [list(map(float, g)) for g in rewards_by_group]
    betas = np.zeros(len(_CONFOUNDER_NAMES), dtype=np.float64)
    within_dof = sum(max(0, len(g) - 1) for g in working_rewards)
    var_removed = 0.0
    tier_gap: float | None = None

    if confounder_debias:
        z_by_group = extract_completion_confounders(completions_by_group)
        working_rewards, betas, within_dof, var_removed, tier_gap = debias_group_rewards(
            working_rewards,
            z_by_group,
            ridge_alpha=confounder_ridge_alpha,
            outcome_dominant=confounder_outcome_dominant,
        )

    shrinkage: float | None = None
    if james_stein_baseline:
        advantages, shrinkage = compute_james_stein_group_advantages(
            working_rewards, best_completion_emphasis=best_completion_emphasis
        )
    else:
        advantages = [compute_group_advantages(g, advantage_method, best_completion_emphasis) for g in working_rewards]

    diagnostics = DebiasDiagnostics(
        n_groups=len(working_rewards),
        n_completions=sum(len(g) for g in working_rewards),
        within_dof=within_dof,
        confounder_betas={name: float(val) for name, val in zip(_CONFOUNDER_NAMES, betas, strict=True)},
        variance_removed_fraction=float(var_removed),
        outcome_tier_gap=tier_gap,
        james_stein_shrinkage=shrinkage,
    )
    return advantages, diagnostics
