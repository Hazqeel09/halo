#!/usr/bin/env python
"""Closed-form Probe-SD hidden-state calibration (arXiv:2609.33290) via single-SVD Golub-Heath-Wahba LOO-PRESS,
convex Platt temperature scaling, weighted conformal abstention (Tibshirani et al. 2019), and zero-hindsight
Counterfactual Fork-SDPO diagnostic prompt formatting."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from scripts.ft_meta.build_v8_broad_corpus import compute_calibration_metrics

_THINK_BLOCK_RE = re.compile(r"<think>.*?(?:</think>|$)", flags=re.DOTALL | re.IGNORECASE)
_MUSE_SELF_CHANNEL_RE = re.compile(
    r"(?:<\|start\|>assistant)?\s*to=self<\|message\|>.*?(?:<\|eom\|>|<\|eot\|>|$)",
    flags=re.DOTALL | re.IGNORECASE,
)
_MUSE_CTRL_TAG_RE = re.compile(r"(?:<\|start\|>assistant\s*)?to=user<\|message\|>|<\|[^|]+\|>", flags=re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```.*?```", flags=re.DOTALL)
_ANSWER_LEAK_RE = re.compile(
    r"\b(?:the\s+(?:correct|gold|final)\s+answer\s+is|gold\s+solution[:\s]|answer\s*[:=]\s*[^\s,;]+)",
    flags=re.IGNORECASE,
)


def _strip_boxed_balanced(text: str, repl: str = "[REDACTED]") -> str:
    """Replace balanced or truncated ``\\boxed{...}`` / ``\\fbox{...}`` spans regardless of nested brace depth."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        matched = None
        for cmd in ("\\boxed{", "\\fbox{"):
            if text.startswith(cmd, i):
                matched = cmd
                break
        if matched is None:
            out.append(text[i])
            i += 1
            continue
        depth = 1
        j = i + len(matched)
        while j < n and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        out.append(repl)
        i = j
    return "".join(out)


_SPELLED_INTS: dict[str, str] = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
    "10": "ten",
    "11": "eleven",
    "12": "twelve",
    "13": "thirteen",
    "14": "fourteen",
    "15": "fifteen",
    "16": "sixteen",
    "17": "seventeen",
    "18": "eighteen",
    "19": "nineteen",
    "20": "twenty",
}
_ORDINAL_MCQ: dict[str, tuple[str, ...]] = {
    "A": ("first", "1st"),
    "B": ("second", "2nd"),
    "C": ("third", "3rd"),
    "D": ("fourth", "4th"),
    "E": ("fifth", "5th"),
    "F": ("sixth", "6th"),
}


def sanitize_zero_hindsight_diagnostic(
    diagnostic: str,
    *,
    forbidden_answer: str | None = None,
    max_words: int = 48,
) -> str:
    """Strip CoT channels (``<think>``, Muse ``to=self``), code fences, nested ``\\boxed{...}``, answer-leak phrases,
    and exact/spelled/fraction-decimal/spaced/ordinal ``forbidden_answer`` leaks so Fork-SDPO is strictly zero-hindsight."""
    cleaned = _THINK_BLOCK_RE.sub(" ", str(diagnostic or ""))
    cleaned = _MUSE_SELF_CHANNEL_RE.sub(" ", cleaned)
    cleaned = _MUSE_CTRL_TAG_RE.sub(" ", cleaned)
    cleaned = _CODE_FENCE_RE.sub(" ", cleaned)
    cleaned = _strip_boxed_balanced(cleaned, "[REDACTED]")
    cleaned = _ANSWER_LEAK_RE.sub("[REDACTED]", cleaned)
    if forbidden_answer is not None:
        ans = str(forbidden_answer).strip()
        if len(ans) >= 2:
            cleaned = re.sub(re.escape(ans), "[REDACTED]", cleaned, flags=re.IGNORECASE)
            # Redact spaced-digit obfuscations (e.g. "4 2" for "42").
            if ans.isdigit():
                spaced = r"\s+".join(re.escape(ch) for ch in ans)
                cleaned = re.sub(rf"(?<!\d){spaced}(?!\d)", "[REDACTED]", cleaned)
            # Redact equivalent decimal form for simple fractions (e.g. "3/4" -> "0.75").
            m_fr = re.fullmatch(r"([+-]?\d+)/(\d+)", ans)
            if m_fr and int(m_fr.group(2)) != 0:
                dec = f"{int(m_fr.group(1)) / int(m_fr.group(2)):.6g}"
                if len(dec) >= 2:
                    cleaned = re.sub(rf"(?<![0-9.]){re.escape(dec)}(?![0-9.])", "[REDACTED]", cleaned)
        elif len(ans) == 1:
            if ans.isalpha():
                u_ans = ans.upper()
                cleaned = re.sub(
                    rf"\b(?:option|choice|answer|letter)\s*\(?{re.escape(ans)}\)?\b",
                    "[REDACTED]",
                    cleaned,
                    flags=re.IGNORECASE,
                )
                cleaned = re.sub(rf"\b{re.escape(u_ans)}\b", "[REDACTED]", cleaned)
                if u_ans in _ORDINAL_MCQ:
                    ords = "|".join(_ORDINAL_MCQ[u_ans])
                    cleaned = re.sub(
                        rf"\b(?:{ords})\s+(?:option|choice|answer|letter)\b",
                        "[REDACTED]",
                        cleaned,
                        flags=re.IGNORECASE,
                    )
            else:
                cleaned = re.sub(
                    rf"(?<![0-9A-Za-z_]){re.escape(ans)}(?![0-9A-Za-z_])",
                    "[REDACTED]",
                    cleaned,
                )
        if ans in _SPELLED_INTS:
            cleaned = re.sub(rf"\b{_SPELLED_INTS[ans]}\b", "[REDACTED]", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    words = cleaned.split()
    if len(words) > max_words:
        cleaned = " ".join(words[:max_words]).rstrip(".,;:") + "."
    return cleaned


@dataclass(frozen=True)
class ProbeSDModel:
    """Closed-form linear hidden-state calibration probe fit at the ``<|eom|>`` thought-to-answer boundary."""

    weights: np.ndarray
    bias: float
    feature_mean: np.ndarray
    ridge_lambda: float
    loo_press_mse: float
    platt_scale: float
    platt_shift: float
    train_ece: float
    train_brier: float

    def predict_logits(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.weights.shape[0]:
            raise ValueError(f"Expected 2-D features [N, {self.weights.shape[0]}], got {x.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError("features must contain only finite values.")
        raw = (x - self.feature_mean) @ self.weights + self.bias
        return self.platt_scale * raw + self.platt_shift

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        z = np.clip(self.predict_logits(features), -35.0, 35.0)
        return 1.0 / (1.0 + np.exp(-z))

    def to_dict(self) -> dict[str, Any]:
        return {
            "dim": int(self.weights.shape[0]),
            "ridge_lambda": float(self.ridge_lambda),
            "loo_press_mse": float(self.loo_press_mse),
            "platt_scale": float(self.platt_scale),
            "platt_shift": float(self.platt_shift),
            "train_ece": float(self.train_ece),
            "train_brier": float(self.train_brier),
        }


def _fit_platt_newton(
    raw_scores: np.ndarray,
    targets: np.ndarray,
    *,
    l2_reg: float = 1e-4,
    max_iter: int = 40,
) -> tuple[float, float]:
    """Strictly convex L2-regularized 2-parameter Platt calibration ``sigmoid(a * s + b)`` via damped Newton-Raphson."""
    s = np.asarray(raw_scores, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    # Smooth target encoding (Platt 1999) prevents divergence on separable binary sets while preserving calibration.
    n_pos = float(np.sum(y > 0.5))
    n_neg = float(len(y) - n_pos)
    t_pos = (n_pos + 1.0) / (n_pos + 2.0)
    t_neg = 1.0 / (n_neg + 2.0)
    y_smooth = np.where(y > 0.5, t_pos, t_neg)

    a, b = 1.0, 0.0
    n = float(len(s))
    for _ in range(max_iter):
        z = np.clip(a * s + b, -35.0, 35.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = np.maximum(p * (1.0 - p), 1e-9)
        diff = p - y_smooth
        g0 = float(np.dot(diff, s)) / n + l2_reg * a
        g1 = float(np.sum(diff)) / n + l2_reg * b
        h00 = float(np.dot(w, s * s)) / n + l2_reg
        h01 = float(np.dot(w, s)) / n
        h11 = float(np.sum(w)) / n + l2_reg
        det = h00 * h11 - h01 * h01
        if det <= 1e-18:
            break
        da = (h11 * g0 - h01 * g1) / det
        db = (-h01 * g0 + h00 * g1) / det
        step = max(abs(da), abs(db))
        scale = min(1.0, 2.0 / max(step, 1e-12))
        a -= scale * da
        b -= scale * db
        if step < 1e-10:
            break
    return float(a), float(b)


def fit_probe_sd_ridge_press(
    features: np.ndarray,
    correct: np.ndarray,
    *,
    lambda_grid: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
) -> ProbeSDModel:
    """Fit Probe-SD ``<|eom|>`` boundary probe via exact single-SVD Golub-Heath-Wahba LOO-PRESS + Platt calibration.

    Matches brute-force N-fold ridge LOO to machine precision (< 1e-10) in O(N * min(N, d)^2) with zero SGD tuning.
    """
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(correct, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0] or x.shape[0] < 4:
        raise ValueError(f"Expected 2-D features [N>=4, D] and 1-D binary targets [N], got {x.shape}, {y.shape}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("features and correct must be strictly finite.")
    if any(v not in (0.0, 1.0) for v in y.tolist()):
        raise ValueError("correct targets must be strictly binary {0, 1}.")
    lambdas = [float(lam) for lam in lambda_grid if math.isfinite(lam) and lam > 0.0]
    if not lambdas:
        raise ValueError("lambda_grid must contain at least one positive finite value.")

    n = x.shape[0]
    x_mean = x.mean(axis=0)
    y_mean = float(y.mean())
    xc = x - x_mean
    yc = y - y_mean

    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    s2 = s * s
    uty = u.T @ yc
    best_lam = lambdas[0]
    best_press = float("inf")
    best_loo_preds = np.full(n, y_mean, dtype=np.float64)

    # Exact Golub-Heath-Wahba LOO residuals including intercept leverage (1 / N) from centering.
    for lam in lambdas:
        filt = s2 / (s2 + lam)
        y_hat_c = u @ (filt * uty)
        h_diag = (1.0 / float(n)) + (u * u) @ filt
        denom = np.maximum(1.0 - h_diag, 1e-9)
        loo_resid = (yc - y_hat_c) / denom
        press = float(np.mean(loo_resid * loo_resid))
        if press < best_press:
            best_press = press
            best_lam = lam
            best_loo_preds = y - loo_resid

    # Refit final ridge weights at exact PRESS-optimal lambda and calibrate via out-of-fold LOO predictions!
    coef_shrink = s / (s2 + best_lam)
    weights = vt.T @ (coef_shrink * uty)
    # Using strictly out-of-fold LOO predictions for Platt scaling prevents overconfident in-sample temperature collapse.
    platt_a, platt_b = _fit_platt_newton(best_loo_preds, y)
    probs = 1.0 / (1.0 + np.exp(-np.clip(platt_a * best_loo_preds + platt_b, -35.0, 35.0)))
    cal = compute_calibration_metrics(probs.tolist(), [int(v) for v in y.tolist()])
    return ProbeSDModel(
        weights=weights,
        bias=y_mean,
        feature_mean=x_mean,
        ridge_lambda=best_lam,
        loo_press_mse=best_press,
        platt_scale=platt_a,
        platt_shift=platt_b,
        train_ece=cal["ece"],
        train_brier=cal["brier"],
    )


def weighted_conformal_abstention_threshold(
    nonconformity_scores: np.ndarray,
    importance_weights: np.ndarray,
    *,
    alpha: float = 0.10,
    test_weight: float | None = None,
) -> float:
    """Exact Tibshirani et al. (2019) Weighted Conformal Prediction quantile under covariate shift.

    Matches ``arah.eval.shift.weighted_conformal_quantile`` identically: returns the smallest calibration score ``q``
    whose cumulative normalized weight reaches ``1 - alpha`` (including ``test_weight`` mass at ``+inf``).
    """
    scores = np.asarray(nonconformity_scores, dtype=np.float64)
    weights = np.asarray(importance_weights, dtype=np.float64)
    if scores.ndim != 1 or weights.ndim != 1 or scores.shape != weights.shape or scores.size == 0:
        raise ValueError("nonconformity_scores and importance_weights must be non-empty 1-D arrays of equal length.")
    if not (np.all(np.isfinite(scores)) and np.all(np.isfinite(weights))):
        raise ValueError("scores and weights must be strictly finite.")
    if np.any(weights < 0.0) or float(np.sum(weights)) <= 0.0:
        raise ValueError("importance_weights must be non-negative with positive sum.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}")
    w_test = float(np.max(weights)) if test_weight is None else float(test_weight)
    if not math.isfinite(w_test) or w_test < 0.0:
        raise ValueError(f"test_weight must be finite and >= 0, got {w_test}")

    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    w_sorted = weights[order]
    denom = float(np.sum(w_sorted)) + w_test
    p_sorted = w_sorted / denom
    cdf = np.cumsum(p_sorted)
    target = 1.0 - float(alpha)
    idx = int(np.searchsorted(cdf, target, side="left"))
    if idx >= s_sorted.size:
        return float("inf")
    return float(s_sorted[idx])


def format_cf_sdpo_teacher_prompt(
    student_prompt: str,
    diagnostic: str,
    *,
    forbidden_answer: str | None = None,
    max_words: int = 48,
) -> str:
    """Build a zero-hindsight-leakage Counterfactual Fork-SDPO self-teacher prompt carrying ONLY an atomic diagnostic.

    Strips ``<think>...</think>``, Muse ``to=self`` channels, fenced code blocks, nested ``\\boxed{...}``, explicit
    gold-answer phrases, and optional ``forbidden_answer`` tokens (including 1-char MCQ/digit answers).
    """
    cleaned = sanitize_zero_hindsight_diagnostic(diagnostic, forbidden_answer=forbidden_answer, max_words=max_words)
    if not cleaned:
        cleaned = "TaskError: previous attempt failed programmatic verification; check boundary cases and derivation."
    return (
        f"{student_prompt.rstrip()}\n\n"
        f"[Verifier Diagnostic — fix this specific failure without skipping steps]: {cleaned}"
    )
