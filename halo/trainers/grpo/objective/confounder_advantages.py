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
    empirical_bayes_mode: str | None = None
    teacher_tiebreak_applied: bool = False
    concise_pass_applied: bool = False
    token_balance_neg_scale: float = 1.0
    selected_ridge_alpha: float | None = None
    domain_stratified_eb: bool = False
    std_free_eb: bool = False
    effort_quantile_applied: bool = False
    concise_think_only: bool = False
    concise_deadzone_chars: float = 0.0
    concise_zero_penalty_efforts: tuple[str, ...] = ()
    concise_min_pass_rate: float = 0.0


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


def extract_completion_confounders(
    completions_by_group: Sequence[Sequence[Any]],
    *,
    think_only: bool = False,
) -> list[np.ndarray]:
    """Standardized ``[G_g, 4]`` surface confounder matrices ``(log_len, think_frac, markdown, repetition)``.

    When ``think_only=True``, ``log_len`` and ``markdown_density``/``repetition_ratio`` are measured strictly on
    internal reasoning text so Chamberlain debiasing never penalizes long user-facing responses (e.g. minimum-length
    instruction-following prompts)."""
    raw_groups: list[np.ndarray] = []
    for completions in completions_by_group:
        rows = np.zeros((len(completions), len(_CONFOUNDER_NAMES)), dtype=np.float64)
        for i, comp in enumerate(completions):
            text, think_chars = _completion_to_text_and_think(comp)
            if think_only:
                think_text = _extract_thinking_text(comp)
                n_len = len(think_text)
                rows[i, 0] = math.log1p(n_len)
                rows[i, 1] = 1.0 if n_len > 0 else 0.0
                rows[i, 2] = (100.0 * len(_MARKDOWN_RE.findall(think_text)) / max(n_len, 1)) if n_len > 0 else 0.0
                rows[i, 3] = _trigram_repetition_ratio(think_text)
            else:
                n_chars = len(text)
                rows[i, 0] = math.log1p(n_chars)
                rows[i, 1] = (think_chars / n_chars) if n_chars > 0 else 0.0
                rows[i, 2] = (100.0 * len(_MARKDOWN_RE.findall(text)) / max(n_chars, 1)) if n_chars > 0 else 0.0
                rows[i, 3] = _trigram_repetition_ratio(text)
        raw_groups.append(rows)
    if not raw_groups:
        return []
    non_empty = [g for g in raw_groups if g.shape[0] > 0]
    if not non_empty:
        return raw_groups
    stacked = np.vstack(non_empty)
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


_LOO_PRESS_ALPHA_GRID: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0)


def select_ridge_alpha_loo_press(
    z_all: np.ndarray,
    r_all: np.ndarray,
    *,
    alphas: Sequence[float] = _LOO_PRESS_ALPHA_GRID,
) -> tuple[float, float]:
    """Exact single-SVD Golub-Heath-Wahba LOO-PRESS ridge penalty selection (inspired by ``arah.cap.sweetspot``).

    Computes one thin SVD ``Z = U S V^T`` and evaluates the exact leave-one-out residual ``(r_i - r_hat_i) / (1 - h_ii)``
    with ``h_ii = sum_j (s_j^2 / (s_j^2 + alpha)) * U_ij^2`` for every ``alpha`` in O(1) SVD.
    Returns ``(best_alpha, best_loo_mse)``.
    """
    if not alphas or any(not math.isfinite(float(a)) or float(a) <= 0.0 for a in alphas):
        raise ValueError("alphas must be a non-empty sequence of finite positive floats.")
    z = np.asarray(z_all, dtype=np.float64)
    r = np.asarray(r_all, dtype=np.float64)
    if z.ndim != 2 or r.ndim != 1 or z.shape[0] != r.shape[0] or z.shape[0] < 2:
        raise ValueError(f"Expected Z [N, d] and r [N] with N >= 2, got Z={z.shape}, r={r.shape}")
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    s2 = s * s
    u_sq = u * u
    ut_r = u.T @ r
    best_alpha = float(alphas[0])
    best_mse = float("inf")
    for alpha in alphas:
        lam = float(alpha)
        filt = s2 / (s2 + lam)
        r_hat = u @ (filt * ut_r)
        h_diag = np.clip(u_sq @ filt, 0.0, 1.0 - 1e-12)
        loo_resid = (r - r_hat) / (1.0 - h_diag)
        mse = float(np.mean(loo_resid * loo_resid))
        if mse < best_mse - 1e-15:
            best_mse = mse
            best_alpha = lam
    return best_alpha, best_mse


def _solve_nnls_ridge(gram: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Exact active-set global minimizer of strictly convex ``0.5 * b^T G b - rhs^T b`` subject to ``b >= 0``.

    For ``d = 4`` confounders (``2^4 = 16`` active subsets), checks the unconstrained solution first and otherwise
    evaluates every feasible active set in closed form, guaranteeing exact KKT optimality and residual reduction.
    """
    d = gram.shape[0]
    unconstrained = np.linalg.solve(gram, rhs)
    if np.all(unconstrained >= 0.0):
        return unconstrained
    best_obj = 0.0
    best_beta = np.zeros(d, dtype=np.float64)
    for mask in range(1, 1 << d):
        active = [i for i in range(d) if (mask >> i) & 1]
        b_sub = np.linalg.solve(gram[np.ix_(active, active)], rhs[active])
        if np.any(b_sub < -1e-12):
            continue
        b = np.zeros(d, dtype=np.float64)
        b[active] = np.maximum(b_sub, 0.0)
        obj = 0.5 * float(b @ (gram @ b)) - float(np.dot(rhs, b))
        if obj < best_obj:
            best_obj = obj
            best_beta = b
    return best_beta


def _fit_chamberlain_system(
    rewards_by_group: Sequence[Sequence[float]],
    z_by_group: Sequence[np.ndarray],
    ridge_alpha: float | str = 1.0,
    *,
    non_negative: bool = False,
) -> tuple[np.ndarray, int, float, float]:
    """Pooled within-prompt fixed-effects ridge (unconstrained or exact NNLS-ridge ``beta >= 0``)."""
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
    fallback_alpha = 1.0 if ridge_alpha == "auto" else float(ridge_alpha)
    if not z_tilde_parts or within_dof <= n_feat:
        return np.zeros(n_feat, dtype=np.float64), within_dof, 0.0, fallback_alpha

    z_all = np.vstack(z_tilde_parts)
    r_all = np.concatenate(r_tilde_parts)
    r_var = float(np.dot(r_all, r_all))
    if r_var <= 1e-12:
        return np.zeros(n_feat, dtype=np.float64), within_dof, 0.0, fallback_alpha

    if ridge_alpha == "auto":
        alpha_val, _ = select_ridge_alpha_loo_press(z_all, r_all)
    else:
        alpha_val = float(ridge_alpha)
    gram = z_all.T @ z_all
    gram[np.arange(n_feat), np.arange(n_feat)] += alpha_val
    rhs = z_all.T @ r_all
    beta = _solve_nnls_ridge(gram, rhs) if non_negative else np.linalg.solve(gram, rhs)
    resid = r_all - (z_all @ beta)
    var_removed = max(0.0, 1.0 - float(np.dot(resid, resid)) / r_var)
    return beta, within_dof, var_removed, alpha_val


def fit_chamberlain_confounder_weights(
    rewards_by_group: Sequence[Sequence[float]],
    z_by_group: Sequence[np.ndarray],
    ridge_alpha: float | str = 1.0,
) -> tuple[np.ndarray, int, float]:
    """Pooled within-prompt fixed-effects ridge ``(Z_tilde^T Z_tilde + alpha I)^-1 Z_tilde^T r_tilde``."""
    beta, dof, vr, _ = _fit_chamberlain_system(
        rewards_by_group, z_by_group, ridge_alpha=ridge_alpha, non_negative=False
    )
    return beta, dof, vr


def _parse_protected_efforts(zero_penalty_efforts: str | Sequence[str] | None) -> frozenset[str]:
    if not zero_penalty_efforts:
        return frozenset()
    if isinstance(zero_penalty_efforts, str):
        return frozenset(tok.strip().lower() for tok in zero_penalty_efforts.split(",") if tok.strip())
    return frozenset(str(tok).strip().lower() for tok in zero_penalty_efforts if str(tok).strip())


def _is_protected_effort(effort: str | float | None, protected: frozenset[str]) -> bool:
    if not protected or effort is None:
        return False
    if isinstance(effort, str):
        return effort.strip().lower() in protected
    for name in protected:
        idx = EFFORT_LEVEL_INDEX.get(name)
        if idx is not None and abs(float(effort) - idx) < 1e-6:
            return True
    return False


def _apply_chamberlain_residuals(
    rewards_by_group: Sequence[Sequence[float]],
    z_by_group: Sequence[np.ndarray],
    effective_beta: np.ndarray,
    bound: float | None,
    *,
    efforts_by_group: Sequence[str | float] | None = None,
    zero_penalty_efforts: str | Sequence[str] | None = None,
) -> list[list[float]]:
    """Subtract bounded within-prompt confounder residuals ``-(Z_tilde @ effective_beta)`` from each group.

    On protected ``zero_penalty_efforts`` (e.g. ``high,xhigh``), zeros ``log_len`` and ``think_frac`` confounder
    slopes so Chamberlain debiasing never stealthily penalizes long-horizon reasoning depth."""
    protected = _parse_protected_efforts(zero_penalty_efforts)
    beta_no_len = effective_beta.copy()
    if beta_no_len.size >= 2:
        beta_no_len[0] = 0.0
        beta_no_len[1] = 0.0
    cleaned: list[list[float]] = []
    for g_idx, (rewards, z_mat) in enumerate(zip(rewards_by_group, z_by_group, strict=True)):
        r_arr = np.asarray(rewards, dtype=np.float64)
        if len(rewards) < 2:
            cleaned.append(r_arr.tolist())
            continue
        eff = efforts_by_group[g_idx] if efforts_by_group is not None else None
        g_beta = beta_no_len if _is_protected_effort(eff, protected) else effective_beta
        z_tilde = z_mat - np.mean(z_mat, axis=0, keepdims=True)
        delta = -(z_tilde @ g_beta)
        if bound is not None and bound > 0.0:
            delta = bound * np.tanh(delta / bound)
        cleaned.append((r_arr + delta).tolist())
    return cleaned


def debias_group_rewards(
    rewards_by_group: Sequence[Sequence[float]],
    z_by_group: Sequence[np.ndarray],
    *,
    ridge_alpha: float | str = 1.0,
    outcome_dominant: bool = True,
) -> tuple[list[list[float]], np.ndarray, int, float, float | None]:
    """Remove pooled within-prompt confounder bias while enforcing strict outcome dominance when tiered."""
    tier_gap = _detect_outcome_tier_gap(rewards_by_group) if outcome_dominant else None
    bound = (_OUTCOME_DOMINANCE_FRACTION * tier_gap) if tier_gap is not None else None
    use_nnls = outcome_dominant and tier_gap is not None
    effective_beta, within_dof, effective_var_removed, _ = _fit_chamberlain_system(
        rewards_by_group, z_by_group, ridge_alpha=ridge_alpha, non_negative=use_nnls
    )
    cleaned = _apply_chamberlain_residuals(rewards_by_group, z_by_group, effective_beta, bound)
    return cleaned, effective_beta, within_dof, effective_var_removed, tier_gap


def _extract_thinking_text(completion: Any) -> str:
    """Extract only internal reasoning text (``reasoning_content`` / ``<think>`` / Muse ``to=self``), never user output."""
    if isinstance(completion, str):
        parts = [m.group(1) for m in _THINK_TAG_RE.finditer(completion)]
        parts.extend(m.group(1) for m in _MUSE_THINK_RE.finditer(completion))
        return "\n".join(parts)
    if isinstance(completion, dict):
        reasoning = str(completion.get("reasoning_content") or "")
        if reasoning:
            return reasoning
        return _extract_thinking_text(str(completion.get("content") or ""))
    if isinstance(completion, list):
        return "\n".join(t for item in completion if (t := _extract_thinking_text(item)))
    return ""


_EFFORT_DEADZONE_MULT: dict[str, float] = {
    "low": 1.0,
    "medium": 2.5,
    "high": 5.0,
    "xhigh": 10.0,
    "max": 12.0,
}


def effort_deadzone_floor(effort: str | float, deadzone_chars: float) -> float:
    """Effort-tiered character deadzone floor below which thinking-length penalties are identically zero."""
    if deadzone_chars <= 0.0:
        return 0.0
    if isinstance(effort, str):
        mult = _EFFORT_DEADZONE_MULT.get(effort.strip().lower(), 2.5)
    else:
        mult = max(1.0, 2.5 ** max(0.0, float(effort)))
    return float(deadzone_chars) * mult


def _effective_shaping_length(
    comp: Any,
    *,
    think_only: bool = False,
    deadzone_floor: float = 0.0,
) -> float:
    """Channel-separated, deadzone-floored character length for conciseness and effort-quantile shaping."""
    full_text, think_chars = _completion_to_text_and_think(comp)
    raw_len = float(think_chars) if think_only else float(len(full_text))
    return max(0.0, raw_len - max(0.0, float(deadzone_floor)))


def apply_concise_pass_preference(
    rewards_by_group: Sequence[Sequence[float]],
    completions_by_group: Sequence[Sequence[Any]],
    raw_rewards_by_group: Sequence[Sequence[float]],
    *,
    weight: float,
    outcome_dominant: bool = True,
    tier_gap: float | None = None,
    think_only: bool = False,
    deadzone_chars: float = 0.0,
    efforts_by_group: Sequence[str | float] | None = None,
    zero_penalty_efforts: str | Sequence[str] | None = None,
    min_pass_rate: float = 0.0,
) -> list[list[float]]:
    """Add strictly outcome-dominant, difficulty-adaptive conciseness credit strictly inside each prompt's passing tier.

    Standardizes log completion length solely across the passing completions of each prompt (requiring >= 2 passes),
    so hard prompts with 1 passing breakthrough keep full credit, failing rollouts never receive a shortness bonus,
    and passing completions strictly dominate failing ones. When ``think_only=True`` and/or ``deadzone_chars > 0``,
    only excess internal thinking above the effort-scaled deadzone is shaped, zero-thinking passes never outrank
    reasoned passes, protected ``zero_penalty_efforts`` receive identically 0.0 length shaping, and hard groups with
    raw pass rate below ``min_pass_rate`` (JET/ALP difficulty gating) receive identically 0.0 length shaping."""
    if weight <= 0.0:
        return [list(map(float, g)) for g in rewards_by_group]
    protected = _parse_protected_efforts(zero_penalty_efforts)
    flat_raw = [float(r) for g in raw_rewards_by_group for r in g]
    if not flat_raw:
        return [list(map(float, g)) for g in rewards_by_group]
    global_max = max(flat_raw)
    global_min = min(flat_raw)
    if global_max <= global_min + 1e-9:
        return [list(map(float, g)) for g in rewards_by_group]
    effective_gap = (
        tier_gap
        if tier_gap is not None
        else (_detect_outcome_tier_gap(raw_rewards_by_group) if outcome_dominant else None)
    )
    if effective_gap is not None:
        scale = float(weight) * effective_gap
        pass_threshold = global_max - 0.5 * effective_gap
    else:
        variances = [float(np.var(g, ddof=1)) for g in raw_rewards_by_group if len(g) >= 2]
        pooled_std = math.sqrt(max(float(np.mean(variances)), 0.0)) if variances else 1.0
        scale = float(weight) * max(pooled_std, 1e-3)
        pass_threshold = global_max - 1e-6

    out: list[list[float]] = []
    for g_idx, (rewards, comps, raw_g) in enumerate(
        zip(rewards_by_group, completions_by_group, raw_rewards_by_group, strict=True)
    ):
        r_arr = np.asarray(rewards, dtype=np.float64)
        eff = efforts_by_group[g_idx] if efforts_by_group is not None else "medium"
        if _is_protected_effort(eff, protected):
            out.append(r_arr.tolist())
            continue
        pass_idx = [i for i, rv in enumerate(raw_g) if float(rv) >= pass_threshold]
        if len(pass_idx) < 2:
            out.append(r_arr.tolist())
            continue
        if min_pass_rate > 0.0 and (len(pass_idx) / max(1, len(raw_g))) < float(min_pass_rate) - 1e-12:
            out.append(r_arr.tolist())
            continue
        # Guard CE-2: under think_only=True, never award a shortness bonus to zero-thinking lucky guesses when
        # reasoned passing completions exist in the same group.
        if think_only:
            reasoned_pass_idx = [i for i in pass_idx if _completion_to_text_and_think(comps[i])[1] > 0]
            if len(reasoned_pass_idx) < len(pass_idx):
                pass_idx = reasoned_pass_idx
            if len(pass_idx) < 2:
                out.append(r_arr.tolist())
                continue
        dz_floor = effort_deadzone_floor(eff, deadzone_chars)
        log_lens = np.asarray(
            [
                math.log1p(_effective_shaping_length(comps[i], think_only=think_only, deadzone_floor=dz_floor))
                for i in pass_idx
            ],
            dtype=np.float64,
        )
        std_l = float(np.std(log_lens))
        if std_l <= 1e-9:
            out.append(r_arr.tolist())
            continue
        u = (log_lens - float(np.mean(log_lens))) / std_l
        delta = -scale * np.tanh(u)
        updated = r_arr.copy()
        for pos, i in enumerate(pass_idx):
            updated[i] += float(delta[pos])
        out.append(updated.tolist())
    return out


def apply_teacher_tiebreak(
    rewards_by_group: Sequence[Sequence[float]],
    teacher_scores_by_group: Sequence[Sequence[float]],
    *,
    weight: float,
    outcome_dominant: bool = True,
    tier_gap: float | None = None,
) -> list[list[float]]:
    """Add strictly outcome-dominant privileged-teacher process credit to break all-pass and all-fail ties."""
    if weight <= 0.0:
        return [list(map(float, g)) for g in rewards_by_group]
    if len(teacher_scores_by_group) != len(rewards_by_group):
        raise ValueError(
            f"teacher_scores has {len(teacher_scores_by_group)} groups but rewards has {len(rewards_by_group)}."
        )
    effective_gap = (
        tier_gap
        if tier_gap is not None
        else (_detect_outcome_tier_gap(rewards_by_group) if outcome_dominant else None)
    )
    if effective_gap is not None:
        scale = float(weight) * effective_gap
    else:
        variances = [float(np.var(g, ddof=1)) for g in rewards_by_group if len(g) >= 2]
        pooled_std = math.sqrt(max(float(np.mean(variances)), 0.0)) if variances else 1.0
        scale = float(weight) * max(pooled_std, 1e-3)

    out: list[list[float]] = []
    for idx, (rewards, t_scores) in enumerate(zip(rewards_by_group, teacher_scores_by_group, strict=True)):
        if len(rewards) != len(t_scores):
            raise ValueError(f"Offline GRPO row {idx}: {len(rewards)} rewards but {len(t_scores)} teacher_scores.")
        r_arr = np.asarray(rewards, dtype=np.float64)
        t_arr = np.asarray(t_scores, dtype=np.float64)
        if not np.all(np.isfinite(t_arr)):
            raise ValueError(f"Non-finite teacher_score in completion group {idx}: {t_scores}")
        if r_arr.size < 2:
            out.append(r_arr.tolist())
            continue
        t_std = float(np.std(t_arr))
        if t_std <= 1e-12:
            out.append(r_arr.tolist())
            continue
        z_tea = (t_arr - float(np.mean(t_arr))) / t_std
        # Smoothly bounded strictly inside (-scale, +scale) so combined with Chamberlain's 0.25*gap bound
        # (and weight <= 0.20), total non-outcome adjustment stays strictly inside (-0.45*gap, +0.45*gap).
        delta = scale * np.tanh(z_tea)
        out.append((r_arr + delta).tolist())
    return out


def _compute_eb_subset(
    group_arrays: list[np.ndarray],
    ref_groups: Sequence[Sequence[float]],
    multi_idx: list[int],
    *,
    best_completion_emphasis: float | str,
    prior_strength: float,
    std_free: bool,
) -> tuple[dict[int, list[float]], float, str]:
    """Core James-Stein / Beta-Binomial empirical-Bayes computation over one stratum of multi-item groups."""
    means = np.asarray([float(np.mean(group_arrays[i])) for i in multi_idx], dtype=np.float64)
    variances = np.asarray([float(np.var(group_arrays[i], ddof=1)) for i in multi_idx], dtype=np.float64)
    sizes = np.asarray([float(group_arrays[i].size) for i in multi_idx], dtype=np.float64)

    n_groups = means.size
    grand_mean = float(np.mean(means))

    ref_vals = np.concatenate([np.asarray(ref_groups[i], dtype=np.float64) for i in multi_idx])
    is_unit_verifier = bool(np.min(ref_vals) >= -1e-6 and np.max(ref_vals) <= 1.0 + 1e-6)

    if prior_strength > 0.0 and is_unit_verifier and n_groups >= 2:
        raw_means = np.asarray([float(np.mean(ref_groups[i])) for i in multi_idx], dtype=np.float64)
        mu = float(np.clip(np.mean(raw_means), 1e-6, 1.0 - 1e-6))
        bernoulli_var = mu * (1.0 - mu)
        g_inv_mean = float(np.mean(1.0 / sizes))
        s2_between = float(np.var(raw_means, ddof=1))
        denom_mom = max(1.0 - g_inv_mean, 1e-9)
        tau2 = max(0.0, (s2_between - bernoulli_var * g_inv_mean) / denom_mom)
        m_cap = max(float(prior_strength), 4.0 * float(np.mean(sizes)))
        if tau2 > 1e-12 and bernoulli_var > tau2:
            m_hat = min((bernoulli_var - tau2) / tau2, m_cap)
        elif tau2 <= 1e-12:
            m_hat = m_cap
        else:
            m_hat = 0.0
        m_eff = max(m_hat, float(prior_strength))
        per_group_shrinkage = sizes / (sizes + m_eff)
        mean_shrinkage = float(np.mean(per_group_shrinkage))
        pooled_std = math.sqrt(max(float(np.mean(variances)), bernoulli_var))
        eb_mode = "beta_binomial"
    else:
        sigma_b2 = float(np.mean(variances / sizes))
        ss_between = float(np.sum((means - grand_mean) ** 2))
        if n_groups >= 4 and ss_between > 1e-12:
            js_scalar = max(0.0, 1.0 - ((n_groups - 3.0) * sigma_b2) / ss_between)
        else:
            js_scalar = 1.0
        if prior_strength > 0.0:
            per_group_shrinkage = np.minimum(js_scalar, sizes / (sizes + float(prior_strength)))
            eb_mode = "james_stein_prior"
        else:
            per_group_shrinkage = np.full(n_groups, js_scalar, dtype=np.float64)
            eb_mode = "james_stein"
        mean_shrinkage = float(np.mean(per_group_shrinkage))
        pooled_std = math.sqrt(max(float(np.mean(variances)), 0.0))

    std_floor = max(0.5 * pooled_std, STD_EPS)
    mapped: dict[int, list[float]] = {}
    for pos, idx in enumerate(multi_idx):
        arr = group_arrays[idx]
        shrink_i = float(per_group_shrinkage[pos])
        baseline = grand_mean + shrink_i * (float(means[pos]) - grand_mean)
        if std_free:
            adv = arr - baseline
        else:
            group_std = math.sqrt(max(float(variances[pos]), 0.0))
            denom = max(group_std, std_floor) + STD_EPS
            adv = (arr - baseline) / denom
        if best_completion_emphasis == "auto":
            pop_std = float(np.std(arr))
            factor = 3.0 + 2.0 * pop_std / (1.0 + pop_std)
        else:
            factor = float(best_completion_emphasis)
        if factor > 1.0:
            adv[(arr == np.max(arr)) & (adv > 0.0)] *= factor
        mapped[idx] = np.clip(adv, -10.0, 10.0).tolist()
    return mapped, mean_shrinkage, eb_mode


def compute_empirical_bayes_group_advantages(
    rewards_by_group: Sequence[Sequence[float]],
    *,
    best_completion_emphasis: float | str = 0.0,
    prior_strength: float = 0.0,
    raw_rewards_by_group: Sequence[Sequence[float]] | None = None,
    domains_by_group: Sequence[str] | None = None,
    std_free: bool = False,
) -> tuple[list[list[float]], float, str]:
    """Positive-part James-Stein or Beta-Binomial empirical-Bayes shrinkage of group baselines across a split.

    When ``domains_by_group`` is given, shrinkage is fit strictly within each domain stratum (pooling singleton strata
    with ``< 2`` multi-item groups into a shared fallback stratum) so hard STEM prompts are never shrunk toward easy
    non-STEM pass rates. When ``std_free=True`` (Dr. GRPO / Tufa Labs Appendix A2), omits noisy ``1 / group_std``.
    """
    group_arrays = [np.asarray(g, dtype=np.float64) for g in rewards_by_group]
    multi_idx = [i for i, arr in enumerate(group_arrays) if arr.size >= 2]
    if not multi_idx:
        return [np.zeros_like(arr).tolist() for arr in group_arrays], 1.0, "none"

    ref_groups = raw_rewards_by_group if raw_rewards_by_group is not None else rewards_by_group
    out: list[list[float]] = [np.zeros_like(arr).tolist() for arr in group_arrays]

    if domains_by_group is None:
        mapped, mean_shrinkage, eb_mode = _compute_eb_subset(
            group_arrays,
            ref_groups,
            multi_idx,
            best_completion_emphasis=best_completion_emphasis,
            prior_strength=prior_strength,
            std_free=std_free,
        )
        for idx, vals in mapped.items():
            out[idx] = vals
        return out, mean_shrinkage, eb_mode

    if len(domains_by_group) != len(rewards_by_group):
        raise ValueError(
            f"domains_by_group has {len(domains_by_group)} entries but rewards has {len(rewards_by_group)} groups."
        )
    by_domain: dict[str, list[int]] = {}
    for idx in multi_idx:
        by_domain.setdefault(str(domains_by_group[idx]), []).append(idx)
    strata: list[list[int]] = []
    singleton_pool: list[int] = []
    for dom in sorted(by_domain):
        idxs = by_domain[dom]
        if len(idxs) >= 2:
            strata.append(idxs)
        else:
            singleton_pool.extend(idxs)
    if len(singleton_pool) >= 2:
        strata.append(singleton_pool)
    elif singleton_pool:
        if strata:
            strata[0].extend(singleton_pool)
        else:
            strata.append(singleton_pool)

    weighted_shrink = 0.0
    total_count = 0
    modes: set[str] = set()
    for stratum in strata:
        mapped, s_val, m_name = _compute_eb_subset(
            group_arrays,
            ref_groups,
            stratum,
            best_completion_emphasis=best_completion_emphasis,
            prior_strength=prior_strength,
            std_free=std_free,
        )
        for idx, vals in mapped.items():
            out[idx] = vals
        weighted_shrink += s_val * len(stratum)
        total_count += len(stratum)
        modes.add(m_name)
    mean_shrinkage = weighted_shrink / max(total_count, 1)
    eb_mode = next(iter(modes)) if len(modes) == 1 else "stratified_mixed"
    return out, mean_shrinkage, eb_mode


def compute_james_stein_group_advantages(
    rewards_by_group: Sequence[Sequence[float]],
    *,
    best_completion_emphasis: float | str = 0.0,
) -> tuple[list[list[float]], float]:
    """Positive-part James-Stein empirical-Bayes shrinkage of group baselines across a split."""
    advs, shrinkage, _ = compute_empirical_bayes_group_advantages(
        rewards_by_group, best_completion_emphasis=best_completion_emphasis, prior_strength=0.0
    )
    return advs, shrinkage


EFFORT_LEVEL_INDEX: dict[str, float] = {
    "low": 0.0,
    "medium": 1.0,
    "high": 2.0,
    "xhigh": 3.0,
    "max": 4.0,
}


def effort_decay_coeff(
    effort: str | float,
    *,
    k0: float = 0.15,
    tau: float = 1.0,
    b_min: float = 0.0,
) -> float:
    """MiniMax-M4 Eq. 26 effort-dependent efficiency coefficient ``k(b) = k0 * exp(-(b - b_min) / tau)``."""
    if not math.isfinite(k0) or k0 < 0.0:
        raise ValueError(f"k0 must be finite and >= 0, got {k0}")
    if not math.isfinite(tau) or tau <= 0.0:
        raise ValueError(f"tau must be finite and > 0, got {tau}")
    b = EFFORT_LEVEL_INDEX[effort.strip().lower()] if isinstance(effort, str) else float(effort)
    if not math.isfinite(b):
        raise ValueError(f"effort level must be finite, got {effort!r}")
    return float(k0 * math.exp(-max(0.0, b - float(b_min)) / float(tau)))


def _infer_interaction_turns(comp: Any) -> float:
    """Infer interaction turn count from a completion (Muse ``<atem:invoke`` / ``<|eom|>`` / multi-message count)."""
    if isinstance(comp, list) and comp and isinstance(comp[0], dict):
        tool_calls = sum(len(m.get("tool_calls") or []) for m in comp if isinstance(m, dict))
        text_all = "\n".join(str(m.get("content") or "") for m in comp if isinstance(m, dict))
        atem_invokes = text_all.count("<atem:invoke")
        return float(max(len(comp), 1 + tool_calls + atem_invokes))
    text, _ = _completion_to_text_and_think(comp)
    return float(1 + text.count("<atem:invoke"))


def apply_effort_quantile_efficiency_penalty(
    rewards_by_group: Sequence[Sequence[float]],
    completions_by_group: Sequence[Sequence[Any]],
    efforts_by_group: Sequence[str | float],
    *,
    k0: float = 0.15,
    tau: float = 1.0,
    length_norm: float = 1024.0,
    turn_weight: float = 0.5,
    turn_norm: float = 4.0,
    quantile_rho: float = 0.25,
    c_max: float = 0.20,
    outcome_dominant: bool = True,
    lengths_by_group: Sequence[Sequence[float]] | None = None,
    turns_by_group: Sequence[Sequence[float]] | None = None,
    raw_rewards_by_group: Sequence[Sequence[float]] | None = None,
    think_only: bool = False,
    deadzone_chars: float = 0.0,
    zero_penalty_efforts: str | Sequence[str] | None = None,
    min_pass_rate: float = 0.0,
) -> list[list[float]]:
    """MiniMax-M4 Sec. 6.2.3 (Eqs. 26-31) effort-dependent, group-relative lower-quantile joint token+turn penalty.

    Applies ``r_eff = -min(c_max_eff, k(b) * ([l - Q_rho(l)]_+ / L_norm + gamma * [n - Q_rho(n)]_+ / N_norm))`` per
    group. Protected ``zero_penalty_efforts`` and hard groups with pass rate below ``min_pass_rate`` receive exact
    zero penalty; when ``outcome_dominant=True`` and discrete outcome tiers exist, ``c_max_eff`` is capped strictly
    below the minimum tier gap so ``min_{R=1} R_tilde > max_{R=0} R_tilde`` holds unconditionally.
    """
    if not (0.0 <= quantile_rho <= 1.0):
        raise ValueError(f"quantile_rho must be in [0, 1], got {quantile_rho}")
    if length_norm <= 0.0 or turn_norm <= 0.0 or turn_weight < 0.0 or c_max < 0.0:
        raise ValueError("Efficiency penalty scales must be positive and weights/caps non-negative.")
    if len(efforts_by_group) != len(rewards_by_group) or len(completions_by_group) != len(rewards_by_group):
        raise ValueError("rewards_by_group, completions_by_group, and efforts_by_group must have equal length.")

    protected = _parse_protected_efforts(zero_penalty_efforts)
    ref_groups = raw_rewards_by_group if raw_rewards_by_group is not None else rewards_by_group
    tier_gap = _detect_outcome_tier_gap(ref_groups) if outcome_dominant else None
    flat_ref = [float(r) for g in ref_groups for r in g]
    pass_thr = (
        (max(flat_ref) - 0.5 * float(tier_gap))
        if (flat_ref and tier_gap is not None)
        else (max(flat_ref) - 1e-6 if flat_ref else 0.5)
    )
    c_cap = float(c_max)
    if tier_gap is not None:
        # Scale proportionally to tier_gap (identical to binary gap=1, strict for any gap in (0, 1]) so stacked
        # debias (<0.50*gap) + teacher (<2*w_t*gap) + concise (<w_c*gap) + effort (<=c_max*gap) < 0.95*gap < gap.
        c_cap = min(float(c_max), 0.25) * float(tier_gap)

    out: list[list[float]] = []
    for g_idx, (rews, comps, eff) in enumerate(
        zip(rewards_by_group, completions_by_group, efforts_by_group, strict=True)
    ):
        r_list = [float(x) for x in rews]
        if len(r_list) < 2 or k0 == 0.0 or c_cap == 0.0 or _is_protected_effort(eff, protected):
            out.append(r_list)
            continue
        if min_pass_rate > 0.0:
            raw_g = ref_groups[g_idx]
            p_rate = sum(1 for rv in raw_g if float(rv) >= pass_thr) / max(1, len(raw_g))
            if p_rate < float(min_pass_rate) - 1e-12:
                out.append(r_list)
                continue
        kb = effort_decay_coeff(eff, k0=k0, tau=tau)
        dz_floor = effort_deadzone_floor(eff, deadzone_chars)
        if lengths_by_group is not None:
            lens = np.asarray(lengths_by_group[g_idx], dtype=np.float64)
        else:
            lens = np.asarray(
                [
                    float(
                        _completion_to_text_and_think(c)[1] if think_only else len(_completion_to_text_and_think(c)[0])
                    )
                    for c in comps
                ],
                dtype=np.float64,
            )
        if turns_by_group is not None:
            turns = np.asarray(turns_by_group[g_idx], dtype=np.float64)
        else:
            turns = np.asarray([_infer_interaction_turns(c) for c in comps], dtype=np.float64)
        q_len = max(float(np.quantile(lens, quantile_rho)), dz_floor)
        q_turn = float(np.quantile(turns, quantile_rho))
        shaped: list[float] = []
        for r_val, l_val, n_val in zip(r_list, lens, turns, strict=True):
            raw_pen = kb * (
                max(0.0, float(l_val) - q_len) / float(length_norm)
                + float(turn_weight) * max(0.0, float(n_val) - q_turn) / float(turn_norm)
            )
            pen = min(c_cap, raw_pen)
            shaped.append(float(r_val - pen))
        out.append(shaped)
    return out


def apply_token_mass_balance(
    advantages_by_group: Sequence[Sequence[float]],
    completions_by_group: Sequence[Sequence[Any]],
    *,
    max_neg_ratio: float,
    lengths_by_group: Sequence[Sequence[float]] | None = None,
) -> tuple[list[list[float]], float]:
    """Enforce split-level token-mass conservation ``sum_{A<0} L_i |A_i| <= max_neg_ratio * sum_{A>0} L_i A_i``.

    Rescales negative advantages uniformly by a single global factor ``kappa in [0, 1]`` when long/frequent failing
    completions outweigh positive token mass, preventing runaway negative unlearning while keeping ordering intact.
    """
    if max_neg_ratio <= 0.0:
        return [list(map(float, g)) for g in advantages_by_group], 1.0
    pos_mass = 0.0
    neg_mass = 0.0
    for g_idx, (advs, comps) in enumerate(zip(advantages_by_group, completions_by_group, strict=True)):
        lens = lengths_by_group[g_idx] if lengths_by_group is not None else None
        for i, (adv, comp) in enumerate(zip(advs, comps, strict=True)):
            a = float(adv)
            if abs(a) <= 1e-12:
                continue
            if lens is not None:
                length = float(lens[i])
                if not math.isfinite(length) or length < 0.0:
                    raise ValueError(f"lengths_by_group must be finite and >= 0, got {lens[i]}")
                if length <= 0.0:
                    continue
            else:
                text, _ = _completion_to_text_and_think(comp)
                length = float(len(text))
                if length <= 0.0:
                    continue
            if a > 0.0:
                pos_mass += length * a
            else:
                neg_mass += length * (-a)

    if neg_mass <= 1e-12:
        scale = 1.0
    elif pos_mass <= 1e-12:
        scale = 0.0
    elif neg_mass > max_neg_ratio * pos_mass:
        scale = float((max_neg_ratio * pos_mass) / neg_mass)
    else:
        scale = 1.0

    if scale == 1.0:
        return [list(map(float, g)) for g in advantages_by_group], 1.0
    balanced = [[float(a) * scale if float(a) < 0.0 else float(a) for a in g] for g in advantages_by_group]
    return balanced, scale


def balance_tokenized_advantages(
    advantages: Sequence[float],
    completion_ids: Sequence[Sequence[int]],
    group_sizes: Sequence[int],
    *,
    max_neg_ratio: float,
    loss_type: str = "dapo",
    stop_ids: frozenset[int] = frozenset(),
) -> tuple[list[float], float, float, float]:
    """Exact post-tokenization supervised token-mass conservation across ``dapo``, ``dr_grpo``, and ``grpo``.

    Returns ``(balanced_advantages, neg_scale, pos_mass, neg_mass)``. Empty completions and stop-only negative rows
    contribute zero mass; ``grpo`` uses row-mean weights (``1.0`` or ``eff_len / len``) matching ``offline_loss``.
    """
    adv_col = [float(a) for a in advantages]
    if max_neg_ratio <= 0.0 or not adv_col:
        return adv_col, 1.0, 0.0, 0.0
    exclude_neg_stop = bool(stop_ids)
    row_mean_loss = loss_type == "grpo"
    pos_mass = 0.0
    neg_mass = 0.0
    for adv_val, c_ids, g_sz in zip(adv_col, completion_ids, group_sizes, strict=True):
        if abs(adv_val) <= 1e-12 or not c_ids:
            continue
        inv_g = 1.0 / max(1.0, float(g_sz))
        if adv_val > 0.0:
            row_weight = 1.0 if row_mean_loss else float(len(c_ids))
            pos_mass += row_weight * inv_g * adv_val
        else:
            eff_len = sum(1 for tid in c_ids if tid not in stop_ids) if exclude_neg_stop else len(c_ids)
            if eff_len <= 0:
                continue
            row_weight = (float(eff_len) / float(len(c_ids))) if row_mean_loss else float(eff_len)
            neg_mass += row_weight * inv_g * (-adv_val)
    if neg_mass > max_neg_ratio * pos_mass and neg_mass > 1e-12:
        neg_scale = 0.0 if pos_mass <= 1e-12 else float((max_neg_ratio * pos_mass) / neg_mass)
        balanced_adv = [a * neg_scale if a < 0.0 else a for a in adv_col]
        return balanced_adv, neg_scale, pos_mass, neg_mass
    return adv_col, 1.0, pos_mass, neg_mass


def score_offline_groups(
    completions_by_group: Sequence[Sequence[Any]],
    rewards_by_group: Sequence[Sequence[float]],
    *,
    advantage_method: str,
    best_completion_emphasis: float | str,
    confounder_debias: bool,
    confounder_ridge_alpha: float | str,
    confounder_outcome_dominant: bool,
    james_stein_baseline: bool,
    james_stein_prior_strength: float = 0.0,
    james_stein_std_free: bool = False,
    domains_by_group: Sequence[str] | None = None,
    teacher_scores_by_group: Sequence[Sequence[float]] | None = None,
    teacher_tiebreak_weight: float = 0.0,
    concise_pass_weight: float = 0.0,
    concise_think_only: bool = False,
    concise_deadzone_chars: float = 0.0,
    concise_zero_penalty_efforts: str | Sequence[str] = "",
    concise_min_pass_rate: float = 0.0,
    effort_quantile_k0: float = 0.0,
    effort_quantile_tau: float = 1.0,
    effort_quantile_rho: float = 0.25,
    effort_quantile_turn_weight: float = 0.5,
    effort_quantile_c_max: float = 0.15,
    efforts_by_group: Sequence[str | float] | None = None,
    token_balance_neg_ratio: float = 0.0,
) -> tuple[list[list[float]], DebiasDiagnostics]:
    """Compute split-level offline GRPO advantages with Chamberlain debiasing, teacher tie-breaking, and EB."""
    for idx, (comps, rews) in enumerate(zip(completions_by_group, rewards_by_group, strict=True)):
        if len(comps) != len(rews):
            raise ValueError(
                f"Offline GRPO row {idx}: {len(comps)} completions but {len(rews)} rewards — each completion needs "
                f"exactly one reward."
            )
        arr = np.asarray(rews, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite reward in completion group {idx}: {rews}")

    raw_rewards: list[list[float]] = [list(map(float, g)) for g in rewards_by_group]
    working_rewards: list[list[float]] = [list(g) for g in raw_rewards]
    betas = np.zeros(len(_CONFOUNDER_NAMES), dtype=np.float64)
    within_dof = sum(max(0, len(g) - 1) for g in working_rewards)
    var_removed = 0.0
    raw_tier_gap = _detect_outcome_tier_gap(raw_rewards) if confounder_outcome_dominant else None
    tier_gap: float | None = None
    selected_alpha: float | None = None

    if confounder_debias:
        z_by_group = extract_completion_confounders(completions_by_group, think_only=concise_think_only)
        tier_gap = raw_tier_gap
        bound = (_OUTCOME_DOMINANCE_FRACTION * tier_gap) if tier_gap is not None else None
        use_nnls = confounder_outcome_dominant and tier_gap is not None
        betas, within_dof, var_removed, selected_alpha = _fit_chamberlain_system(
            working_rewards, z_by_group, ridge_alpha=confounder_ridge_alpha, non_negative=use_nnls
        )
        working_rewards = _apply_chamberlain_residuals(
            working_rewards,
            z_by_group,
            betas,
            bound,
            efforts_by_group=efforts_by_group,
            zero_penalty_efforts=concise_zero_penalty_efforts,
        )

    teacher_applied = False
    if teacher_tiebreak_weight > 0.0:
        if teacher_scores_by_group is None:
            raise ValueError(
                f"teacher_tiebreak_weight={teacher_tiebreak_weight} requires dataset column 'teacher_scores', "
                f"which was not provided."
            )
        working_rewards = apply_teacher_tiebreak(
            working_rewards,
            teacher_scores_by_group,
            weight=teacher_tiebreak_weight,
            outcome_dominant=confounder_outcome_dominant,
            tier_gap=raw_tier_gap,
        )
        if tier_gap is None:
            tier_gap = raw_tier_gap
        teacher_applied = True

    concise_applied = False
    if concise_pass_weight > 0.0:
        working_rewards = apply_concise_pass_preference(
            working_rewards,
            completions_by_group,
            raw_rewards,
            weight=concise_pass_weight,
            outcome_dominant=confounder_outcome_dominant,
            tier_gap=raw_tier_gap,
            think_only=concise_think_only,
            deadzone_chars=concise_deadzone_chars,
            efforts_by_group=efforts_by_group,
            zero_penalty_efforts=concise_zero_penalty_efforts,
            min_pass_rate=concise_min_pass_rate,
        )
        if tier_gap is None:
            tier_gap = raw_tier_gap
        concise_applied = True

    effort_quantile_applied = False
    if effort_quantile_k0 > 0.0:
        eff_list = list(efforts_by_group) if efforts_by_group is not None else ["medium"] * len(working_rewards)
        c_max_safe = (
            min(float(effort_quantile_c_max), 0.20 * float(raw_tier_gap))
            if (confounder_outcome_dominant and raw_tier_gap is not None)
            else float(effort_quantile_c_max)
        )
        working_rewards = apply_effort_quantile_efficiency_penalty(
            working_rewards,
            completions_by_group,
            eff_list,
            k0=effort_quantile_k0,
            tau=effort_quantile_tau,
            turn_weight=effort_quantile_turn_weight,
            quantile_rho=effort_quantile_rho,
            c_max=c_max_safe,
            outcome_dominant=confounder_outcome_dominant,
            raw_rewards_by_group=raw_rewards,
            think_only=concise_think_only,
            deadzone_chars=concise_deadzone_chars,
            zero_penalty_efforts=concise_zero_penalty_efforts,
            min_pass_rate=concise_min_pass_rate,
        )
        if tier_gap is None:
            tier_gap = raw_tier_gap
        effort_quantile_applied = True

    shrinkage: float | None = None
    eb_mode: str | None = None
    if james_stein_baseline:
        advantages, shrinkage, eb_mode = compute_empirical_bayes_group_advantages(
            working_rewards,
            best_completion_emphasis=best_completion_emphasis,
            prior_strength=james_stein_prior_strength,
            raw_rewards_by_group=raw_rewards,
            domains_by_group=domains_by_group,
            std_free=james_stein_std_free,
        )
    else:
        advantages = [compute_group_advantages(g, advantage_method, best_completion_emphasis) for g in working_rewards]

    neg_scale = 1.0
    if token_balance_neg_ratio > 0.0:
        advantages, neg_scale = apply_token_mass_balance(
            advantages, completions_by_group, max_neg_ratio=token_balance_neg_ratio
        )

    diagnostics = DebiasDiagnostics(
        n_groups=len(working_rewards),
        n_completions=sum(len(g) for g in working_rewards),
        within_dof=within_dof,
        confounder_betas={name: float(val) for name, val in zip(_CONFOUNDER_NAMES, betas, strict=True)},
        variance_removed_fraction=float(var_removed),
        outcome_tier_gap=tier_gap,
        james_stein_shrinkage=shrinkage,
        empirical_bayes_mode=eb_mode,
        teacher_tiebreak_applied=teacher_applied,
        concise_pass_applied=concise_applied,
        token_balance_neg_scale=neg_scale,
        selected_ridge_alpha=selected_alpha,
        domain_stratified_eb=bool(james_stein_baseline and domains_by_group is not None),
        std_free_eb=bool(james_stein_baseline and james_stein_std_free),
        effort_quantile_applied=effort_quantile_applied,
        concise_think_only=concise_think_only,
        concise_deadzone_chars=float(concise_deadzone_chars),
        concise_zero_penalty_efforts=tuple(sorted(_parse_protected_efforts(concise_zero_penalty_efforts))),
        concise_min_pass_rate=float(concise_min_pass_rate),
    )
    return advantages, diagnostics
