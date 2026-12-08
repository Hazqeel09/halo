"""The privileged-teacher OPD term both SDPG arms add to their base objective (arXiv:2606.04036)."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch

from halo.configs.distillation import SDPGArguments
from halo.trainers.distillation.divergences import require_divergence
from halo.trainers.distillation.martingale_governor import ConformalMartingaleGovernor


def beta_warmup_decay(
    step: int,
    total_steps: int,
    beta_base: float,
    warmup_steps: int,
    decay_steps: int,
) -> float:
    """``beta(k) = beta_base * min(1, k / T_warm) * min(1, (T - k) / T_decay)``; constant when
    ``warmup_steps=decay_steps=0``."""
    if beta_base == 0.0:
        return 0.0
    warm = 1.0 if warmup_steps <= 0 else min(1.0, step / warmup_steps)
    # An unset total (<=0) must not zero OPD for the whole run.
    decay_inactive = decay_steps <= 0 or total_steps <= 0
    decay = 1.0 if decay_inactive else min(1.0, max(0.0, (total_steps - step) / decay_steps))
    return beta_base * warm * decay


@contextmanager
def privileged_teacher_pass(model: torch.nn.Module) -> Iterator[None]:
    """eval() as well as no_grad: train-mode dropout would perturb the teacher target."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        if was_training:
            model.train()


class OPDTermMixin:
    """Holds the :class:`SDPGArguments` tunables as ``self.sdpg``; the host trainer's ``self.state`` drives the
    schedule."""

    def _adopt_sdpg_arguments(self, kwargs: dict, *, exclude: frozenset[str] = frozenset()) -> None:
        self.sdpg = SDPGArguments.pop_from(kwargs, exclude=exclude)
        self.sdpg_loss_fn = require_divergence(self.sdpg.sdpg_loss, jsd_beta=self.sdpg.sdpg_jsd_beta)
        self.sdpg_wrong_loss_fn = (
            require_divergence(self.sdpg.sdpg_fork_wrong_loss, jsd_beta=self.sdpg.sdpg_jsd_beta)
            if self.sdpg.sdpg_fork_wrong_loss
            else None
        )
        self._martingale_governor: ConformalMartingaleGovernor | None = (
            ConformalMartingaleGovernor(
                alpha=self.sdpg.sdpg_martingale_alpha,
                warmup_steps=self.sdpg.sdpg_martingale_warmup_steps,
            )
            if self.sdpg.sdpg_martingale_alpha > 0.0
            else None
        )

    def _get_martingale_governor(self) -> ConformalMartingaleGovernor | None:
        if self.sdpg.sdpg_martingale_alpha <= 0.0:
            return None
        gov = getattr(self, "_martingale_governor", None)
        if gov is None:
            gov = ConformalMartingaleGovernor(
                alpha=self.sdpg.sdpg_martingale_alpha,
                warmup_steps=self.sdpg.sdpg_martingale_warmup_steps,
            )
            self._martingale_governor = gov
        return gov

    def _wrong_row_loss_fn(self):
        fn = getattr(self, "sdpg_wrong_loss_fn", None)
        if fn is None and self.sdpg.sdpg_fork_wrong_loss:
            fn = require_divergence(self.sdpg.sdpg_fork_wrong_loss, jsd_beta=self.sdpg.sdpg_jsd_beta)
            self.sdpg_wrong_loss_fn = fn
        return fn

    def _apply_martingale_damping(
        self,
        beta: float,
        *,
        training: bool,
        fork_metrics: dict[str, torch.Tensor],
        opd_loss: torch.Tensor,
    ) -> tuple[float, dict[str, float]]:
        """Update the anytime-valid conformal martingale governor on train steps and return ``(beta_eff, metrics)``."""
        gov = self._get_martingale_governor()
        if gov is None:
            return beta, {}
        if training:
            # Prefer fork entropy when tracked; omit microbatches with zero shielded forks (e.g. wrong-outcome rows)
            # via NaN so 0.0 placeholders never contaminate the martingale mean as false entropy collapse.
            if "opd_fork_h_stu" in fork_metrics:
                shield_frac = fork_metrics.get("opd_fork_shield_frac", 0.0)
                sf = float(shield_frac.item()) if torch.is_tensor(shield_frac) else float(shield_frac)
                if sf > 0.0:
                    probe = fork_metrics["opd_fork_h_stu"]
                    val = float(probe.item()) if torch.is_tensor(probe) else float(probe)
                else:
                    val = float("nan")
            else:
                probe = opd_loss.detach()
                val = float(probe.item()) if torch.is_tensor(probe) else float(probe)
            damping = gov.observe(int(self.state.global_step), val, device=opd_loss.device)
        else:
            damping = gov.damping
        return beta * damping, gov.metrics()

    def _opd_beta(self) -> float:
        return beta_warmup_decay(
            int(self.state.global_step),
            int(self.state.max_steps),
            self.sdpg.sdpg_beta_base,
            self.sdpg.sdpg_beta_warmup_steps,
            self.sdpg.sdpg_beta_decay_steps,
        )

    @staticmethod
    def _opd_metrics(opd_loss: torch.Tensor, beta: float) -> dict[str, torch.Tensor | float]:
        return {"opd_loss": opd_loss.detach(), "opd_beta": beta}
