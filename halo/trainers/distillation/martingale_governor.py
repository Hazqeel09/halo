"""Anytime-valid plug-in conformal test martingale collapse governor for self-distillation (Vovk et al. 2003;
Fedorova et al. 2012; Ramdas et al. 2023). Tracks step-level fork-entropy drift strictly causally and dampens OPD
beta smoothly when non-exchangeable drift exceeds the Ville threshold ``log(1 / alpha)``."""

import math

import torch
import torch.distributed as dist

_BET_LAMBDAS: tuple[float, ...] = tuple(-0.95 + 1.90 * k / 19.0 for k in range(20))
_LOG_NUM_BETS = math.log(len(_BET_LAMBDAS))


def _deterministic_unit(step_index: int) -> float:
    """Deterministic tie-breaking uniform ``theta in (0, 1)`` from SplitMix64 on ``step_index`` (rank-uniform)."""
    z = (step_index * 0x9E3779B97F4A7C15 + 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    # Open interval (0, 1) so p_t never hits exact 0 or 1 under ties.
    return ((z >> 11) + 0.5) / float(1 << 53)


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _logsumexp(values: list[float]) -> float:
    hi = max(values)
    if not math.isfinite(hi):
        return hi
    return hi + math.log(sum(math.exp(v - hi) for v in values))


class ConformalMartingaleGovernor:
    """Microbatch-invariant, rank-uniform plug-in conformal test martingale dampening OPD beta under drift."""

    def __init__(self, *, alpha: float, warmup_steps: int = 4) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if warmup_steps < 2:
            raise ValueError(f"warmup_steps must be >= 2, got {warmup_steps}")
        self.alpha = float(alpha)
        self.warmup_steps = int(warmup_steps)
        self.log_threshold = math.log(1.0 / self.alpha)
        self._active_step: int | None = None
        self._step_buffer: list[float] = []
        self._warmup_values: list[float] = []
        self._anchor: float | None = None
        self._scores: list[float] = []
        self._log_bets: list[float] = [0.0] * len(_BET_LAMBDAS)
        self.log_m: float = 0.0
        self.log_max_m: float = 0.0
        self.damping: float = 1.0

    def _commit_step(self, sum_val: float, count: int, *, device: torch.device | None = None) -> None:
        """Advance the causal martingale by one optimizer step's globally averaged metric (DDP-collective-safe)."""
        total_sum = float(sum_val) if (count > 0 and math.isfinite(sum_val)) else 0.0
        total_count = float(count) if (count > 0 and math.isfinite(sum_val)) else 0.0
        if dist.is_available() and dist.is_initialized():
            tensor = torch.tensor([total_sum, total_count], dtype=torch.float64, device=device or torch.device("cpu"))
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            total_sum, total_count = float(tensor[0].item()), float(tensor[1].item())
        if total_count <= 0.0:
            return
        value = total_sum / total_count
        if not math.isfinite(value):
            return

        if self._anchor is None:
            self._warmup_values.append(value)
            if len(self._warmup_values) >= self.warmup_steps:
                self._anchor = _median(self._warmup_values)
                # Seed leave-one-out warmup non-conformity scores so calibration residuals are not biased downward
                # relative to out-of-sample post-warmup steps.
                for idx, w in enumerate(self._warmup_values):
                    others = self._warmup_values[:idx] + self._warmup_values[idx + 1 :]
                    self._scores.append(abs(w - _median(others)))
            return

        score = abs(value - self._anchor)
        greater = sum(1 for prev in self._scores if prev > score)
        equal = sum(1 for prev in self._scores if prev == score)
        self._scores.append(score)
        n = len(self._scores)
        theta = _deterministic_unit(n)
        p_val = (greater + theta * (equal + 1.0)) / float(n)
        p_val = min(max(p_val, 1e-12), 1.0 - 1e-12)

        centered = 2.0 * p_val - 1.0
        for idx, lam in enumerate(_BET_LAMBDAS):
            self._log_bets[idx] += math.log(max(1.0 + lam * centered, 1e-12))

        self.log_m = _logsumexp(self._log_bets) - _LOG_NUM_BETS
        if self.log_m > self.log_max_m:
            self.log_max_m = self.log_m
        excess = max(0.0, self.log_m - self.log_threshold)
        self.damping = 1.0 / (1.0 + excess)

    def observe(self, global_step: int, metric: float, *, device: torch.device | None = None) -> float:
        """Record a microbatch scalar for ``global_step``; commits the prior step once ``global_step`` advances.

        Non-finite ``metric`` (e.g. an unshielded wrong-outcome microbatch with no fork tokens) is omitted from the
        step mean while still keeping step transitions aligned across distributed ranks.
        Returns the current step's damping factor in ``(0, 1]`` (constant across all microbatches of a step).
        """
        if self._active_step is None:
            self._active_step = global_step
        elif global_step > self._active_step:
            sum_val = sum(self._step_buffer)
            count = len(self._step_buffer)
            self._step_buffer.clear()
            self._active_step = global_step
            self._commit_step(sum_val, count, device=device)
        if math.isfinite(metric):
            self._step_buffer.append(float(metric))
        return self.damping

    def flush(self, *, device: torch.device | None = None) -> float:
        """Explicitly commit buffered microbatches of the current step (useful in unit tests)."""
        sum_val = sum(self._step_buffer)
        count = len(self._step_buffer)
        self._step_buffer.clear()
        self._commit_step(sum_val, count, device=device)
        return self.damping

    def metrics(self) -> dict[str, float]:
        return {
            "opd_martingale_log_m": self.log_m,
            "opd_martingale_damping": self.damping,
        }
