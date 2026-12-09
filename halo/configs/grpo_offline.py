from dataclasses import dataclass, field
from typing import ClassVar, Literal

from transformers import TrainingArguments

from halo.config_validation import ValidatedConfig, present, reject_non_default_args, require_finite, require_int
from halo.configs.grpo import ChunkedLogprobsArguments
from halo.configs.script_arguments import (
    CommonScriptArguments,
    DatasetNumProcArguments,
    GenerationEvalArguments,
    ModelInitKwargsArguments,
    VisionTrainingArguments,
)


@dataclass
class OfflineGRPOScriptArguments(VisionTrainingArguments, GenerationEvalArguments, CommonScriptArguments):
    PROJECT_NAME: ClassVar[str] = "offline-grpo-tuning"
    # Not a key: the prompt column is where the VLM run dispatch looks for image parts, and it is always ``prompt``.
    conversation_field: ClassVar[str] = "prompt"

    images_field: str | None = field(
        default=None,
        metadata={
            "help": "VLM only: dataset column holding each group's image(s), renamed to 'images'. They fill the "
            "prompt's image placeholders in order, else lead its first user turn, and every completion of the group "
            "sees them. Setting it declares the run VLM on a multimodal checkpoint."
        },
    )


@dataclass
class OfflineGRPOConfig(
    ChunkedLogprobsArguments, DatasetNumProcArguments, ModelInitKwargsArguments, ValidatedConfig, TrainingArguments
):
    RETIRED_CHOICES: ClassVar[dict[str, dict[str, str]]] = {
        "loss_type": {
            "bnpo": "it divided each micro-batch by its own weighted token count. The step-wide weighted token mean "
            "is 'dapo'; 'grpo' weighs each completion alike whatever its length. Set loss_type to 'dapo' or 'grpo'."
        }
    }
    max_prompt_length: int | None = field(
        default=512,
        metadata={
            "help": "Prompt budget in tokens; a longer prompt is left-truncated, keeping the tokens nearest the "
            "completion. Unset = no cap, which pipeline parallelism refuses."
        },
    )
    max_completion_length: int | None = field(
        default=None,
        metadata={
            "help": "Completion budget in tokens; a longer stored completion is truncated from the end. Unset = no "
            "cap, which loss_type='dr_grpo' (its normalizer) and pipeline parallelism refuse."
        },
    )
    # Not a key: the trainer writes pipeline parallelism's fixed row length here, and the attribute's presence is how a
    # config declares rows to the EP capacity gate.
    max_length: int | None = field(default=None, init=False)
    kl_beta: float = field(
        default=0.0, metadata={"help": "Coefficient of the KL penalty to the reference policy; 0 = no KL term."}
    )
    disable_dropout: bool = field(default=True, metadata={"help": "Whether to disable dropout in the model."})
    advantage_method: Literal["z_norm", "minmax", "quantile_norm", "quantile_uniform", "robust"] = field(
        default="quantile_norm",
        metadata={
            "help": "How rewards map to advantages: 'z_norm' (z-score), 'minmax' ([-1, 1]), 'quantile_norm' "
            "(inverse normal CDF of ranks), 'quantile_uniform' ([-1, 1]) or 'robust' (median/IQR, outlier-resistant)."
        },
    )
    best_completion_emphasis: float | str = field(
        default=0.0,
        metadata={
            "help": "Boost of the best completion(s) per group: 0.0 = off, a float > 1.0 a fixed boost (1.5 = "
            "+50%), 'auto' std-adaptive. A value in (0.0, 1.0] is rejected as a silent no-op. "
            "See agent-docs/reference/configuration-reference.md#offlinegrpoconfig."
        },
    )
    min_log_prob: float | None = field(
        default=-3.0,
        metadata={
            "help": "Clip floor for completion tokens with negative advantages (-3.0 ≈ 5% probability), below 0; "
            "prevents instability from extremely low-probability tokens. Unset = no clipping."
        },
    )
    initial_min_log_prob: float | None = field(
        default=None,
        metadata={
            "help": "When set, linearly schedules min_log_prob from this start value to its final value over "
            "training; below 0, refused without min_log_prob. A start near minus the mean CE loss on the SFT data works."
        },
    )
    drop_degenerate_groups: bool = field(
        default=False,
        metadata={
            "help": "Drop groups whose completions all scored exactly the same reward, or that hold fewer than two, "
            "at tokenization: their all-zero advantages carry no gradient yet dilute the loss normalizer. Near-ties "
            "are kept, since the rank-based advantage methods train them at full scale."
        },
    )
    loss_type: Literal["grpo", "dapo", "dr_grpo"] = field(
        default="dapo",
        metadata={
            "help": "Loss normalization over the optimizer step's rows, each weighted 1/group_size: 'dapo' (the "
            "weighted token mean, a row weighing w·tokens), 'grpo' (each row's token mean, then the weighted row "
            "mean, a row weighing w) or 'dr_grpo' (the weighted token sum over the summed weights times "
            "max_completion_length, a row weighing w·tokens, length-bias-free)."
        },
    )
    policy_gradient_formulation: Literal["prob_weighted", "reinforce"] = field(
        default="prob_weighted",
        metadata={
            "help": "Per-token policy gradient: 'prob_weighted' (L = -π·A, conservative, with no importance ratio) "
            "or 'reinforce' (L = -log π·A, unscaled, more aggressive and less stable offline)."
        },
    )
    confounder_debias: bool = field(
        default=False,
        metadata={
            "help": "Fit a split-level pooled within-prompt Chamberlain ridge regression on completion surface "
            "confounders (log length, thinking fraction, markdown density, trigram repetition) and subtract "
            "confounder bias from rewards before computing advantages."
        },
    )
    confounder_ridge_alpha: float = field(
        default=1.0,
        metadata={
            "help": "L2 ridge penalty (> 0) for split-level Chamberlain confounder debiasing. Refused off its "
            "default when confounder_debias is false or confounder_auto_ridge is true."
        },
    )
    confounder_auto_ridge: bool = field(
        default=False,
        metadata={
            "help": "Select Chamberlain ridge penalty via exact single-SVD Golub-Heath-Wahba LOO-PRESS. "
            "Refused when confounder_debias is false."
        },
    )
    confounder_outcome_dominant: bool = field(
        default=True,
        metadata={
            "help": "Enforce strict outcome dominance on discrete/tiered verifier rewards so confounder debiasing "
            "ranks style strictly within outcome tiers and never flips a passing rollout below a failing one. "
            "Refused off its default when confounder_debias is false."
        },
    )
    james_stein_baseline: bool = field(
        default=False,
        metadata={
            "help": "Use positive-part James-Stein empirical-Bayes shrinkage for group reward baselines across "
            "the split instead of unshrunk per-group sample means."
        },
    )
    james_stein_prior_strength: float = field(
        default=0.0,
        metadata={
            "help": "Minimum empirical-Bayes prior pseudo-count M (>= 0) for James-Stein / Beta-Binomial group "
            "baseline shrinkage (0 = pure normal James-Stein; > 0 enables Beta-Binomial MoM on [0, 1] rewards "
            "with minimum shrinkage floor G / (G + M)). Refused off its default when james_stein_baseline is false."
        },
    )
    james_stein_std_free: bool = field(
        default=False,
        metadata={
            "help": "Omit noisy per-group std division in empirical-Bayes advantages (Dr. GRPO / Tufa Labs Appendix "
            "A2: A = r - mu_EB). Refused when james_stein_baseline is false."
        },
    )
    teacher_tiebreak_weight: float = field(
        default=0.0,
        metadata={
            "help": "Strictly outcome-dominant weight in [0, 0.20] for privileged-teacher process tie-breaking "
            "from dataset column 'teacher_scores' (0 = off). Ranks reasoning traces inside tied all-pass / "
            "all-fail groups without ever flipping passing rollouts below failing ones."
        },
    )
    concise_pass_weight: float = field(
        default=0.0,
        metadata={
            "help": "Strictly outcome-dominant difficulty-adaptive conciseness weight in [0, 0.20] (0 = off). "
            "Within each prompt's passing completions (>= 2 passes), prefers shorter correct traces without "
            "ever penalizing single-pass breakthroughs, rewarding short failures, or flipping pass below fail."
        },
    )
    concise_think_only: bool = field(
        default=False,
        metadata={
            "help": "Apply length shaping (concise_pass_weight, effort_quantile_k0, and Chamberlain log_len) "
            "strictly to internal thinking channels (reasoning_content / <think> / to=self) with zero length "
            "pressure on user-facing final responses (prevents minimum-length instruction-following regressions). "
            "Refused when confounder_debias, concise_pass_weight, and effort_quantile_k0 are all off."
        },
    )
    concise_deadzone_chars: float = field(
        default=0.0,
        metadata={
            "help": "Effort-scaled thinking-channel deadzone floor in characters (>= 0; multiplied by 1x/2.5x/5x/10x "
            "for low/medium/high/xhigh) below which concise_pass_weight and effort_quantile_k0 apply zero length "
            "penalty (prevents premature cognitive miserliness on edge-case coding/math tasks). Refused when both "
            "concise_pass_weight and effort_quantile_k0 are 0."
        },
    )
    concise_zero_penalty_efforts: str = field(
        default="",
        metadata={
            "help": "Comma-separated reasoning effort tiers (e.g. 'high,xhigh,max') on which ALL length and "
            "efficiency shaping (concise_pass_weight, effort_quantile_k0, and Chamberlain log_len debiasing) is "
            "strictly zeroed, preserving unconstrained long-horizon frontier reasoning ceilings. Refused when "
            "confounder_debias, concise_pass_weight, and effort_quantile_k0 are all off."
        },
    )
    concise_min_pass_rate: float = field(
        default=0.0,
        metadata={
            "help": "JET/ALP difficulty-gating minimum group pass rate in [0, 1] required before concise_pass_weight "
            "or effort_quantile_k0 applies length pressure (0 = all groups). Hard low-pass-rate groups below this "
            "threshold receive zero length penalty, preserving Pass@k breakthroughs. Refused when both "
            "concise_pass_weight and effort_quantile_k0 are 0."
        },
    )
    effort_quantile_k0: float = field(
        default=0.0,
        metadata={
            "help": "MiniMax-M4 Sec. 6.2.3 effort-dependent group-relative lower-quantile token+turn penalty "
            "base strength k0 >= 0 (0 = off; decays exponentially with reasoning effort low > med > high > xhigh)."
        },
    )
    effort_quantile_tau: float = field(
        default=1.0,
        metadata={
            "help": "Exponential decay constant tau (> 0) for effort_quantile_k0 across effort levels. "
            "Refused off its default when effort_quantile_k0 is 0."
        },
    )
    effort_quantile_rho: float = field(
        default=0.25,
        metadata={
            "help": "Group-relative lower quantile rho in [0, 1] subtracted before penalizing length/turn tails. "
            "Refused off its default when effort_quantile_k0 is 0."
        },
    )
    effort_quantile_turn_weight: float = field(
        default=0.5,
        metadata={
            "help": "Relative weight gamma (>= 0) on group-relative interaction turn excess alongside token length. "
            "Refused off its default when effort_quantile_k0 is 0."
        },
    )
    effort_quantile_c_max: float = field(
        default=0.15,
        metadata={
            "help": "Maximum effort-quantile efficiency deduction in [0, 0.20] preserving strict outcome dominance "
            "(MiniMax-M4 Eq. 31). Refused off its default when effort_quantile_k0 is 0."
        },
    )
    token_balance_neg_ratio: float = field(
        default=0.0,
        metadata={
            "help": "Maximum ratio (> 0; 0 = off) of split-level negative to positive token-weighted advantage mass "
            "(sum_{A<0} L_i |A_i| <= ratio * sum_{A>0} L_i A_i). Prevents runaway negative unlearning when hard "
            "prompts have low pass rates and longer failing completions."
        },
    )
    negative_exclude_eos: bool = field(
        default=False,
        metadata={
            "help": "Zero the policy-gradient term on EOS/stop tokens for negative-advantage rows while keeping "
            "positive-advantage updates and KL anchors intact (prevents no-stop length collapse)."
        },
    )
    fork_entropy_quantile: float = field(
        default=0.0,
        metadata={
            "help": "Per-completion entropy quantile in [0, 1) above which decision-fork tokens receive boosted "
            "policy-gradient credit (mean-1 normalized per row; 0 = off)."
        },
    )
    fork_entropy_boost: float = field(
        default=1.0,
        metadata={
            "help": "Extra relative policy-gradient weight (>= 0) on tokens at or above fork_entropy_quantile "
            "(e.g. 2.0 weights top-20% forks ~3x before row mean-1 normalization). Refused off its default when "
            "fork_entropy_quantile is 0."
        },
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        # The ``float | str`` union bypasses the Literal gate: a misspelled sentinel fails only in ``datasets.map``.
        emphasis = self.best_completion_emphasis
        if isinstance(emphasis, str):
            if emphasis != "auto":
                raise ValueError(
                    f"best_completion_emphasis must be 'auto' or a number, got {emphasis!r}; "
                    f"'auto' is the only string sentinel (std-adaptive boost)."
                )
        else:
            require_finite(owner, best_completion_emphasis=emphasis)
            if emphasis != 0.0 and not emphasis > 1.0:
                raise ValueError(
                    f"best_completion_emphasis must be 0.0 (off), a value > 1.0 (a boost), or 'auto', got "
                    f"{emphasis}. The consumer applies the factor only when it exceeds 1.0, so (0.0, 1.0] "
                    f"and negative values are silent no-ops."
                )
        require_finite(owner, ge=0, why=" (0 = no KL term)", kl_beta=self.kl_beta)
        # A floor at or above 0 clamps every negative-advantage token to that constant, zeroing their gradient.
        require_finite(
            owner,
            lt=0,
            why=" (log probabilities are <= 0)",
            **present(min_log_prob=self.min_log_prob, initial_min_log_prob=self.initial_min_log_prob),
        )
        if self.initial_min_log_prob is not None and self.min_log_prob is None:
            raise ValueError(
                f"initial_min_log_prob={self.initial_min_log_prob} schedules min_log_prob, which is unset: there is "
                f"no floor to schedule toward. Set min_log_prob, or drop initial_min_log_prob."
            )
        require_int(
            owner,
            ge=1,
            **present(
                max_prompt_length=self.max_prompt_length,
                max_completion_length=self.max_completion_length,
            ),
        )
        require_finite(owner, gt=0, confounder_ridge_alpha=self.confounder_ridge_alpha)
        require_finite(owner, ge=0, james_stein_prior_strength=self.james_stein_prior_strength)
        require_finite(owner, ge=0, le=0.20, teacher_tiebreak_weight=self.teacher_tiebreak_weight)
        require_finite(owner, ge=0, le=0.20, concise_pass_weight=self.concise_pass_weight)
        require_finite(owner, ge=0, concise_deadzone_chars=self.concise_deadzone_chars)
        require_finite(owner, ge=0, le=1.0, concise_min_pass_rate=self.concise_min_pass_rate)
        require_finite(owner, ge=0, effort_quantile_k0=self.effort_quantile_k0)
        require_finite(owner, gt=0, effort_quantile_tau=self.effort_quantile_tau)
        require_finite(owner, ge=0, le=1.0, effort_quantile_rho=self.effort_quantile_rho)
        require_finite(owner, ge=0, effort_quantile_turn_weight=self.effort_quantile_turn_weight)
        require_finite(owner, ge=0, le=0.20, effort_quantile_c_max=self.effort_quantile_c_max)
        if self.teacher_tiebreak_weight + self.concise_pass_weight > 0.20 + 1e-12:
            raise ValueError(
                f"teacher_tiebreak_weight ({self.teacher_tiebreak_weight}) + concise_pass_weight "
                f"({self.concise_pass_weight}) exceeds 0.20: combined non-outcome tie-break adjustments must stay "
                f"within 0.20 * tier_gap to guarantee strict outcome dominance alongside Chamberlain debiasing."
            )
        eff_pen_cap = self.effort_quantile_c_max if self.effort_quantile_k0 > 0.0 else 0.0
        # Exact worst-case pass-minus-fail gap erosion: Chamberlain uses <= 0.50*gap (pass -0.25, fail +0.25),
        # teacher_tiebreak shifts both tiers (<= 2*w_t*gap), concise_pass shifts passes only (<= w_c*gap), and
        # effort_quantile deducts in [-c_max, 0] (<= c_max*gap). Bounding 2*w_t + w_c + c_max <= 0.45 guarantees
        # >= 0.05 * tier_gap strict outcome dominance across every feasible configuration.
        non_chamb_erosion = 2.0 * self.teacher_tiebreak_weight + self.concise_pass_weight + eff_pen_cap
        if non_chamb_erosion > 0.45 + 1e-12:
            raise ValueError(
                f"Worst-case non-Chamberlain outcome-gap erosion "
                f"(2*teacher_tiebreak + concise_pass + effort_quantile_c_max = {non_chamb_erosion:.3f}) "
                f"exceeds 0.45: must preserve >= 0.05 * tier_gap strict outcome-dominance margin alongside Chamberlain."
            )
        require_finite(owner, ge=0, token_balance_neg_ratio=self.token_balance_neg_ratio)
        require_finite(owner, ge=0, lt=1, fork_entropy_quantile=self.fork_entropy_quantile)
        require_finite(owner, ge=0, fork_entropy_boost=self.fork_entropy_boost)
        if not (
            self.confounder_debias
            or self.teacher_tiebreak_weight > 0.0
            or self.concise_pass_weight > 0.0
            or self.effort_quantile_k0 > 0.0
        ):
            reject_non_default_args(
                "Offline GRPO with confounder_debias, teacher_tiebreak_weight, concise_pass_weight, and "
                "effort_quantile_k0 off",
                self,
                "confounder_outcome_dominant",
            )
        if not (self.confounder_debias or self.concise_pass_weight > 0.0 or self.effort_quantile_k0 > 0.0):
            reject_non_default_args(
                "Offline GRPO with confounder_debias, concise_pass_weight, and effort_quantile_k0 off",
                self,
                "concise_think_only",
                "concise_zero_penalty_efforts",
            )
        if self.concise_pass_weight == 0.0 and self.effort_quantile_k0 == 0.0:
            reject_non_default_args(
                "Offline GRPO with concise_pass_weight and effort_quantile_k0 off",
                self,
                "concise_deadzone_chars",
                "concise_min_pass_rate",
            )
        if self.effort_quantile_k0 == 0.0:
            reject_non_default_args(
                "Offline GRPO with effort_quantile_k0 off",
                self,
                "effort_quantile_tau",
                "effort_quantile_rho",
                "effort_quantile_turn_weight",
                "effort_quantile_c_max",
            )
        if not self.confounder_debias:
            reject_non_default_args(
                "Offline GRPO with confounder_debias off",
                self,
                "confounder_ridge_alpha",
                "confounder_auto_ridge",
            )
        elif self.confounder_auto_ridge:
            reject_non_default_args(
                "Offline GRPO with confounder_auto_ridge on (LOO-PRESS selects the ridge penalty automatically)",
                self,
                "confounder_ridge_alpha",
            )
        if self.james_stein_baseline:
            reject_non_default_args(
                "Offline GRPO with james_stein_baseline on (replaces advantage_method with empirical-Bayes baselines)",
                self,
                "advantage_method",
            )
        else:
            reject_non_default_args(
                "Offline GRPO with james_stein_baseline off",
                self,
                "james_stein_prior_strength",
                "james_stein_std_free",
            )
        if self.fork_entropy_quantile == 0.0:
            reject_non_default_args(
                "Offline GRPO with fork_entropy_quantile off",
                self,
                "fork_entropy_boost",
            )
