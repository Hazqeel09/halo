#!/usr/bin/env python
"""EB-CGRPO: pooled within-prompt Chamberlain confounder debiasing, strict outcome dominance on discrete verifier
tiers, positive-part James-Stein baselines, and OfflineGRPOConfig / OfflineGRPOTrainer fail-loud guards."""

import math
import types

import numpy as np
import pytest
import torch
from datasets import Dataset
from transformers import Qwen2Config, Qwen2ForCausalLM

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.objective.confounder_advantages import (
    apply_teacher_tiebreak,
    apply_token_mass_balance,
    compute_empirical_bayes_group_advantages,
    compute_james_stein_group_advantages,
    debias_group_rewards,
    extract_completion_confounders,
    fit_chamberlain_confounder_weights,
    score_offline_groups,
)
from halo.trainers.grpo.objective.offline_loss import (
    fork_entropy_credit_weights,
    offline_token_objective,
)
from halo.trainers.grpo.offline.group_rows import _PRECOMPUTED_ADVANTAGES_COLUMN, tokenize_offline_splits
from halo.trainers.grpo.offline.offline_rules import reject_missing_teacher_scores, reject_presharded_pooled_advantages
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer


class _StubTokenizer:
    bos_token_id = None
    eos_token_id = 2
    pad_token_id = 0

    def __call__(self, text, **kwargs):
        if isinstance(text, list):
            return {"input_ids": [[1, 3, 2] for _ in text]}
        return {"input_ids": [1, 3, 2]}

    def decode(self, ids, **kwargs):
        return "tok"


def test_extract_completion_confounders_handles_strings_muse_reasoning_and_chat_dicts():
    groups = [
        [
            "Short plain answer 42.",
            "<think>Let me carefully check 6 * 7 = 42 step by step.</think>\n# Heading\n- bullet\n**bold**\n"
            + "repeat me now " * 8,
            "<|start|>assistant to=self<|message|>Internal Muse reasoning trace.<|eom|>"
            "<|start|>assistant to=user<|message|>42<|eot|>",
            " to=self<|message|>Post-prompt rendered Muse reasoning trace.<|eom|>"
            "<|start|>assistant to=user<|message|>42<|eot|>",
            {"role": "assistant", "reasoning_content": "Internal reasoning.", "content": "42"},
        ]
    ]
    z_list = extract_completion_confounders(groups)
    assert len(z_list) == 1
    z = z_list[0]
    assert z.shape == (5, 4)
    assert np.all(np.isfinite(z))
    # Row 1 is longest, has highest markdown density and repetition ratio.
    assert z[1, 0] > z[0, 0]
    assert z[1, 2] > z[0, 2]
    assert z[1, 3] > z[0, 3]
    # Row 0 has no thinking; rows 1..4 all carry thinking (<think>, full Muse, post-prompt Muse, reasoning_content).
    for idx in (1, 2, 3, 4):
        assert z[idx, 1] > z[0, 1]


def test_pooled_chamberlain_recovers_planted_confounder_bias_on_small_groups():
    """On 48 groups of G=4 (where per-group regression with 4 confounders would have -1 DoF), pooled within-prompt
    Chamberlain ridge accurately recovers the planted surface-style weights and removes spurious length bias."""
    rng = np.random.default_rng(42)
    n_groups, group_size = 48, 4
    completions_by_group = []
    for g in range(n_groups):
        group_comps = []
        for k in range(group_size):
            n_words = int(rng.integers(5, 80))
            n_bullets = int(rng.integers(0, 6))
            rep = int(rng.integers(0, 5))
            body = " ".join(f"w{g}_{k}_{i}" for i in range(n_words))
            if n_bullets:
                body = "\n".join(f"- item {b}" for b in range(n_bullets)) + "\n" + body
            if rep:
                body = body + " " + ("loop token here " * (rep + 2))
            group_comps.append(body)
        completions_by_group.append(group_comps)

    z_by_group = extract_completion_confounders(completions_by_group)
    true_beta = np.array([1.2, 0.0, 0.7, -0.5])
    rewards_by_group = []
    for g in range(n_groups):
        prompt_effect = rng.normal(0.0, 3.0)
        true_quality = rng.normal(0.0, 0.3, size=group_size)
        rewards = prompt_effect + true_quality + z_by_group[g] @ true_beta
        rewards_by_group.append(rewards.tolist())

    est_beta, within_dof, var_removed = fit_chamberlain_confounder_weights(
        rewards_by_group, z_by_group, ridge_alpha=0.1
    )
    assert within_dof == n_groups * (group_size - 1)
    assert var_removed > 0.75
    assert est_beta[0] == pytest.approx(true_beta[0], abs=0.15)
    assert est_beta[2] == pytest.approx(true_beta[2], abs=0.15)
    assert est_beta[3] == pytest.approx(true_beta[3], abs=0.15)

    cleaned, _, _, _, tier_gap = debias_group_rewards(
        rewards_by_group, z_by_group, ridge_alpha=0.1, outcome_dominant=True
    )
    assert tier_gap is None
    raw_len_corr = np.corrcoef(
        np.concatenate([z[:, 0] - z[:, 0].mean() for z in z_by_group]),
        np.concatenate([np.asarray(r) - np.mean(r) for r in rewards_by_group]),
    )[0, 1]
    clean_len_corr = np.corrcoef(
        np.concatenate([z[:, 0] - z[:, 0].mean() for z in z_by_group]),
        np.concatenate([np.asarray(r) - np.mean(r) for r in cleaned]),
    )[0, 1]
    assert abs(raw_len_corr) > 0.65
    assert abs(clean_len_corr) < 0.05


def test_strict_outcome_dominance_prevents_pass_fail_sign_flips_on_binary_verifiers():
    """Even when passing (r=1) completions are dramatically longer than failing (r=0) completions, every passing
    rollout strictly dominates every failing rollout in its group, while concise passes still beat verbose passes."""
    completions_by_group = []
    rewards_by_group = []
    for g in range(24):
        short_fail = f"Wrong answer {g}."
        med_fail = f"Wrong guess {g} " + " ".join(f"failword{g}_{i}" for i in range(6))
        concise_pass = f"Correct {g} " + " ".join(f"step{g}_{i}" for i in range(25))
        bloated_pass = f"Correct {g} " + " ".join(f"verbose{g}_{i}" for i in range(120))
        completions_by_group.append([short_fail, med_fail, concise_pass, bloated_pass])
        rewards_by_group.append([0.0, 0.0, 1.0, 1.0])

    z_by_group = extract_completion_confounders(completions_by_group)
    cleaned, beta, _, _, tier_gap = debias_group_rewards(
        rewards_by_group, z_by_group, ridge_alpha=1.0, outcome_dominant=True
    )
    assert tier_gap == pytest.approx(1.0)
    assert beta[0] > 0.0
    for group_clean in cleaned:
        fail_max = max(group_clean[0], group_clean[1])
        pass_min = min(group_clean[2], group_clean[3])
        assert pass_min > fail_max + 0.45, f"pass_min={pass_min} did not strictly dominate fail_max={fail_max}"
        assert group_clean[2] > group_clean[3]


def test_strict_outcome_dominance_holds_under_collinear_repetitive_confounders():
    """Even when length and trigram repetition are heavily collinear, ridge stays well-conditioned and strict outcome
    dominance still guarantees zero pass/fail sign flips."""
    completions_by_group = [
        [f"No {g}", f"No {g} " + "dup " * 5, f"Yes {g} " + "dup " * 25, f"Yes {g} " + "dup " * 120] for g in range(16)
    ]
    rewards_by_group = [[0.0, 0.0, 1.0, 1.0] for _ in range(16)]
    z_by_group = extract_completion_confounders(completions_by_group)
    cleaned, beta, _, _, tier_gap = debias_group_rewards(
        rewards_by_group, z_by_group, ridge_alpha=1.0, outcome_dominant=True
    )
    assert tier_gap == pytest.approx(1.0)
    assert np.all(np.isfinite(beta))
    for group_clean in cleaned:
        assert min(group_clean[2], group_clean[3]) > max(group_clean[0], group_clean[1]) + 0.45


def test_james_stein_lowers_baseline_mse_and_bounds_degenerate_groups():
    """Positive-part James-Stein shrinks noisy small-G baselines toward the grand mean (lower MSE than raw group
    means) and gives finite, bounded, sign-correct advantages to degenerate all-pass and all-fail groups."""
    rng = np.random.default_rng(123)
    n_groups, group_size = 60, 4
    true_means = rng.normal(0.5, 0.35, size=n_groups)
    rewards_by_group = [rng.normal(mu, 1.0, size=group_size).tolist() for mu in true_means]
    rewards_by_group.append([1.0, 1.0, 1.0, 1.0])
    rewards_by_group.append([0.0, 0.0, 0.0, 0.0])

    raw_means = np.array([np.mean(g) for g in rewards_by_group[:n_groups]])
    advs, shrinkage = compute_james_stein_group_advantages(rewards_by_group)
    assert 0.0 <= shrinkage < 0.9

    grand_mean = float(np.mean([np.mean(g) for g in rewards_by_group]))
    js_means = grand_mean + shrinkage * (raw_means - grand_mean)
    mse_raw = float(np.mean((raw_means - true_means) ** 2))
    mse_js = float(np.mean((js_means - true_means) ** 2))
    assert mse_js < mse_raw

    all_pass_adv = advs[-2]
    all_fail_adv = advs[-1]
    assert all(math.isfinite(x) and 0.0 < x < 3.0 for x in all_pass_adv)
    assert all(math.isfinite(x) and -3.0 < x < 0.0 for x in all_fail_adv)


def test_tokenize_offline_splits_precomputes_eb_cgrpo_and_strips_temporary_column():
    rows = {
        "prompt": [f"Solve {i}" for i in range(10)],
        "completions": [
            [
                f"ans {i}",
                " ".join(f"mid{i}_{j}" for j in range(10)),
                " ".join(f"long{i}_{j}" for j in range(30)),
            ]
            for i in range(10)
        ],
        "rewards": [[0.0, 1.0, 1.0] if i % 2 == 0 else [0.0, 0.0, 1.0] for i in range(10)],
    }
    raw_ds = Dataset.from_dict(rows)
    args = OfflineGRPOConfig(
        output_dir="/tmp/eb_cgrpo_test",
        confounder_debias=True,
        confounder_ridge_alpha=1.0,
        confounder_outcome_dominant=True,
        james_stein_baseline=True,
        dataset_num_proc=1,
    )
    tok = _StubTokenizer()
    train_out, eval_out = tokenize_offline_splits(raw_ds, None, args, tok, None, None)
    assert eval_out is None
    assert _PRECOMPUTED_ADVANTAGES_COLUMN not in train_out.column_names
    assert len(train_out) == 30
    expected_advs, diag = score_offline_groups(
        rows["completions"],
        rows["rewards"],
        advantage_method=args.advantage_method,
        best_completion_emphasis=args.best_completion_emphasis,
        confounder_debias=True,
        confounder_ridge_alpha=1.0,
        confounder_outcome_dominant=True,
        james_stein_baseline=True,
    )
    flat_expected = [a for g in expected_advs for a in g]
    assert train_out["advantage"] == pytest.approx(flat_expected)
    assert diag.n_groups == 10 and diag.n_completions == 30


def test_drop_degenerate_groups_excludes_dropped_groups_from_pooled_statistics():
    """When drop_degenerate_groups=True, dropped all-pass/all-fail groups must not contaminate pooled Chamberlain or
    James-Stein statistics fitted on the kept groups."""
    kept_comps = [[f"a{i}", f"mid{i} " + " ".join(f"w{i}_{k}" for k in range(12))] for i in range(6)]
    kept_rews = [[0.0, 1.0] for _ in range(6)]
    degen_comps = [[f"d{i}", f"d{i} extra"] for i in range(4)]
    degen_rews = [[1.0, 1.0] for _ in range(4)]

    ds_with_degen = Dataset.from_dict(
        {
            "prompt": [f"p{i}" for i in range(10)],
            "completions": kept_comps + degen_comps,
            "rewards": kept_rews + degen_rews,
        }
    )
    ds_kept_only = Dataset.from_dict(
        {
            "prompt": [f"p{i}" for i in range(6)],
            "completions": kept_comps,
            "rewards": kept_rews,
        }
    )
    args = OfflineGRPOConfig(
        output_dir="/tmp/eb_cgrpo_degen",
        confounder_debias=True,
        james_stein_baseline=True,
        drop_degenerate_groups=True,
        dataset_num_proc=1,
    )
    tok = _StubTokenizer()
    out_with, _ = tokenize_offline_splits(ds_with_degen, None, args, tok, None, None)
    out_kept, _ = tokenize_offline_splits(ds_kept_only, None, args, tok, None, None)
    assert len(out_with) == len(out_kept) == 12
    assert out_with["advantage"] == pytest.approx(out_kept["advantage"])


def test_offline_grpo_eb_cgrpo_config_and_presharded_fail_loud():
    with pytest.raises(ValueError, match="confounder_debias"):
        OfflineGRPOConfig(output_dir="/tmp/t", confounder_debias=False, confounder_ridge_alpha=2.0)
    with pytest.raises(ValueError, match="confounder_debias"):
        OfflineGRPOConfig(output_dir="/tmp/t", confounder_debias=False, confounder_outcome_dominant=False)
    with pytest.raises(ValueError, match="confounder_ridge_alpha"):
        OfflineGRPOConfig(output_dir="/tmp/t", confounder_debias=True, confounder_ridge_alpha=0.0)
    with pytest.raises(ValueError, match="presharded"):
        host = object.__new__(OfflineGRPOTrainer)
        args = types.SimpleNamespace(
            max_prompt_length=64,
            max_completion_length=64,
            advantage_method="z_norm",
            best_completion_emphasis=0.0,
            min_log_prob=None,
            loss_type="grpo",
            policy_gradient_formulation="prob_weighted",
            kl_beta=0.0,
            use_chunked_grpo_logprobs=False,
            confounder_debias=True,
            james_stein_baseline=False,
        )
        # Must fail loud BEFORE resolve_trainer_model / prepare_policy_model even when model=None.
        OfflineGRPOTrainer.__init__(
            host,
            model=None,
            args=args,
            processing_class=_StubTokenizer(),
            dataset_presharded=True,
        )

    with pytest.raises(ValueError, match="james_stein_baseline"):
        OfflineGRPOConfig(output_dir="/tmp/t", james_stein_baseline=False, james_stein_prior_strength=1.0)
    with pytest.raises(ValueError, match="teacher_tiebreak_weight"):
        OfflineGRPOConfig(output_dir="/tmp/t", teacher_tiebreak_weight=0.25)
    with pytest.raises(ValueError, match="teacher_scores"):
        ds_no_teacher = Dataset.from_dict({"prompt": ["p"], "completions": [["a", "b"]], "rewards": [[0.0, 1.0]]})
        reject_missing_teacher_scores(
            ds_no_teacher, None, OfflineGRPOConfig(output_dir="/tmp/t", teacher_tiebreak_weight=0.1)
        )


def test_beta_binomial_eb_rescues_degenerate_binary_splits_and_scales_with_group_size():
    """On a bimodal mostly-degenerate binary split (30 all-pass, 14 all-fail, 4 mixed, G=4 — matching live Glimmer
    rollouts), Beta-Binomial EB with prior_strength=1.0 prevents shrinkage collapsing near 1.0 and gives stronger,
    calibrated finite advantages to all-pass and all-fail groups; smaller groups shrink more than larger groups."""
    rewards = (
        [[1.0] * 4 for _ in range(30)] + [[0.0] * 4 for _ in range(14)] + [[1.0, 1.0, 0.0, 0.0] for _ in range(4)]
    )
    adv_norm, shrink_norm, mode_norm = compute_empirical_bayes_group_advantages(rewards, prior_strength=0.0)
    adv_bb, shrink_bb, mode_bb = compute_empirical_bayes_group_advantages(rewards, prior_strength=1.0)
    assert mode_norm == "james_stein"
    assert mode_bb == "beta_binomial"
    assert shrink_norm > 0.95
    assert shrink_bb <= 0.80
    # All-pass groups receive strictly positive, bounded advantages; all-fail receive strictly negative, bounded ones.
    assert adv_bb[0][0] > adv_norm[0][0] > 0.0
    assert adv_bb[30][0] < adv_norm[30][0] < 0.0
    assert all(math.isfinite(x) and abs(x) < 3.0 for g in adv_bb for x in g)

    # Unequal group sizes G in {2, 4, 8}: smaller G shrinks closer to grand mean -> larger |adv| on all-pass.
    unequal = [[1.0, 1.0], [1.0] * 4, [1.0] * 8, [0.0, 0.0], [0.0] * 4, [0.0] * 8]
    adv_un, _, mode_un = compute_empirical_bayes_group_advantages(unequal, prior_strength=1.0)
    assert mode_un == "beta_binomial"
    assert adv_un[0][0] > adv_un[1][0] > adv_un[2][0] > 0.0


def test_teacher_tiebreak_ranks_tied_groups_while_preserving_strict_outcome_dominance():
    """Privileged-teacher scores break ties inside all-pass and all-fail groups AND, even when combined with
    Chamberlain debiasing and adversarial teacher scores, never flip a passing rollout below a failing rollout."""
    comps = [
        [
            f"Wrong {g}.",
            f"Wrong {g} " + " ".join(f"fw{g}_{i}" for i in range(6)),
            f"Right {g} " + " ".join(f"cw{g}_{i}" for i in range(25)),
            f"Right {g} " + " ".join(f"vw{g}_{i}" for i in range(120)),
        ]
        for g in range(16)
    ]
    # Add 2 all-pass and 2 all-fail tied groups.
    comps += [[f"Pass {k} " + " ".join(f"p{k}_{i}" for i in range(15)) for k in range(4)] for _ in range(2)]
    comps += [[f"Fail {k} " + " ".join(f"f{k}_{i}" for i in range(15)) for k in range(4)] for _ in range(2)]
    rewards = [[0.0, 0.0, 1.0, 1.0] for _ in range(16)] + [[1.0] * 4] * 2 + [[0.0] * 4] * 2
    # Adversarial teacher scores on mixed groups (favoring failing rollouts!), ordered scores on tied groups.
    t_scores = [[5.0, 4.0, -4.0, -5.0] for _ in range(16)] + [[-2.0, -0.5, 0.5, 2.0]] * 4

    advs, diag = score_offline_groups(
        comps,
        rewards,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        confounder_debias=True,
        confounder_ridge_alpha=1.0,
        confounder_outcome_dominant=True,
        james_stein_baseline=True,
        james_stein_prior_strength=1.0,
        teacher_scores_by_group=t_scores,
        teacher_tiebreak_weight=0.18,
    )
    assert diag.teacher_tiebreak_applied is True
    assert diag.empirical_bayes_mode == "beta_binomial"
    # Mixed groups: passing rollouts (indices 2, 3) STILL strictly dominate failing rollouts (indices 0, 1).
    for g in range(16):
        assert min(advs[g][2], advs[g][3]) > max(advs[g][0], advs[g][1]) + 0.05
    # Tied all-pass and all-fail groups: monotonically ordered by privileged-teacher score!
    for g in range(16, 20):
        assert advs[g][0] < advs[g][1] < advs[g][2] < advs[g][3]

    # Direct tiebreak helper checks non-finite refusal.
    with pytest.raises(ValueError, match="Non-finite teacher_score"):
        apply_teacher_tiebreak([[1.0, 1.0]], [[0.5, float("nan")]], weight=0.1)


def test_token_mass_balance_prevents_hard_regime_negative_unlearning():
    """On a hard low-pass-rate split (33% pass, 112 all-fail vs 44 all-pass, long failures vs short passes — matching
    live v2 hard math), token-mass conservation caps sum_{A<0} L_i |A_i| <= ratio * sum_{A>0} L_i A_i while
    preserving positive advantages and strict within-group ordering."""
    short_pass = "Concise derivation " + "x" * 200
    long_fail = "Rambling wrong derivation " + "y" * 520
    comps = [[short_pass] * 4 for _ in range(44)] + [[long_fail] * 4 for _ in range(112)]
    comps += [[short_pass, short_pass, long_fail, long_fail] for _ in range(44)]
    rewards = [[1.0] * 4 for _ in range(44)] + [[0.0] * 4 for _ in range(112)]
    rewards += [[1.0, 1.0, 0.0, 0.0] for _ in range(44)]

    adv_unbal, _ = score_offline_groups(
        comps,
        rewards,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        confounder_debias=True,
        confounder_ridge_alpha=1.0,
        confounder_outcome_dominant=True,
        james_stein_baseline=True,
        james_stein_prior_strength=1.0,
        token_balance_neg_ratio=0.0,
    )
    adv_bal, diag_bal = score_offline_groups(
        comps,
        rewards,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        confounder_debias=True,
        confounder_ridge_alpha=1.0,
        confounder_outcome_dominant=True,
        james_stein_baseline=True,
        james_stein_prior_strength=1.0,
        token_balance_neg_ratio=0.8,
    )

    def _masses(advs):
        pos = sum(len(c) * a for cg, ag in zip(comps, advs, strict=True) for c, a in zip(cg, ag, strict=True) if a > 0)
        neg = sum(
            len(c) * (-a) for cg, ag in zip(comps, advs, strict=True) for c, a in zip(cg, ag, strict=True) if a < 0
        )
        return pos, neg

    pos_u, neg_u = _masses(adv_unbal)
    pos_b, neg_b = _masses(adv_bal)
    assert neg_u > pos_u * 1.4  # Confirm severe net-negative imbalance before balancing!
    assert 0.0 < diag_bal.token_balance_neg_scale < 0.7
    assert pos_b == pytest.approx(pos_u, rel=1e-12)
    assert neg_b == pytest.approx(0.8 * pos_b, rel=1e-9)

    # All-negative split collapses negative scale safely to 0.0 (no pure unlearning).
    bal_zero, sc_zero = apply_token_mass_balance([[-1.0, -0.5]], [["aaa", "bbb"]], max_neg_ratio=0.8)
    assert sc_zero == 0.0
    assert bal_zero == [[0.0, 0.0]]

    # Config & presharded fail-loud guards for v3 fields.
    with pytest.raises(ValueError, match="fork_entropy_quantile"):
        OfflineGRPOConfig(output_dir="/tmp/t", fork_entropy_quantile=0.0, fork_entropy_boost=2.0)
    with pytest.raises(ValueError, match="token_balance_neg_ratio"):
        reject_presharded_pooled_advantages(
            OfflineGRPOConfig(output_dir="/tmp/t", token_balance_neg_ratio=0.8), presharded=True
        )


def test_fork_entropy_credit_weights_and_negative_eos_protection_and_chunked_parity(tmp_path):
    """Verify mean-1 fork-entropy weighting, negative-row EOS masking (keeping positive EOS and KL intact), and exact
    forward + gradient parity between full-logits and chunked OfflineGRPOTrainer paths."""
    ent = torch.tensor([[0.1, 0.2, 0.3, 0.4, 2.5], [1.0, 1.0, 1.0, 1.0, 1.0]])
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]])
    w = fork_entropy_credit_weights(ent, mask, quantile=0.8, boost=2.0)
    assert w[0, 4] > 2.5 * w[0, 0]
    assert w[0].mean().item() == pytest.approx(1.0, abs=1e-6)
    # Constant-entropy row stays uniform 1.0 on active positions, 0.0 on padding.
    torch.testing.assert_close(w[1], torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0]))

    # Negative EOS zeroing only drops PG on negative stop tokens while keeping KL anchor intact.
    logps = torch.tensor([[-0.4, -0.5, -0.3], [-0.4, -0.5, -0.3]])
    ref_logps = torch.tensor([[-0.2, -0.2, -0.2], [-0.2, -0.2, -0.2]])
    adv = torch.tensor([1.0, -1.0])
    pg_w = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]])
    loss_t, vals = offline_token_objective(
        logps,
        logps,
        adv,
        policy_gradient_formulation="prob_weighted",
        beta=0.1,
        ref_logps=ref_logps,
        pg_token_weights=pg_w,
    )
    assert vals["pg_objective"][1, 2].item() == pytest.approx(0.0)
    assert vals["pg_objective"][0, 2].item() > 0.0
    assert vals["kl"][1, 2].item() > 0.0
    assert loss_t[1, 2].item() == pytest.approx(0.1 * vals["kl"][1, 2].item(), rel=1e-6)

    # Full-logits vs chunked forward & gradient parity with fork entropy + negative EOS protection!
    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        eos_token_id=2,
        pad_token_id=0,
    )
    base_state = {k: v.clone() for k, v in Qwen2ForCausalLM(cfg).state_dict().items()}
    batch = {
        "prompt_input_ids": torch.tensor([[1, 4, 5], [1, 6, 7]]),
        "prompt_attention_mask": torch.tensor([[1, 1, 1], [1, 1, 1]]),
        "completion_input_ids": torch.tensor([[8, 9, 10, 11, 2], [12, 13, 14, 2, 0]]),
        "completion_attention_mask": torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]]),
        "advantage": torch.tensor([0.8, -0.6]),
        "group_size": torch.tensor([2, 2]),
    }
    ds = Dataset.from_dict({"prompt": ["p"], "completions": [["a", "b"]], "rewards": [[1.0, 0.0]]})

    outputs = []
    for chunked in (False, True):
        model = Qwen2ForCausalLM(cfg).to(torch.float32)
        model.load_state_dict(base_state)
        args = OfflineGRPOConfig(
            output_dir=str(tmp_path / f"run_{chunked}"),
            per_device_train_batch_size=2,
            max_prompt_length=16,
            max_completion_length=16,
            kl_beta=0.0,
            use_chunked_grpo_logprobs=chunked,
            negative_exclude_eos=True,
            fork_entropy_quantile=0.75,
            fork_entropy_boost=2.0,
            min_log_prob=-1.5,
            remove_unused_columns=False,
        )
        trainer = OfflineGRPOTrainer(
            model=model,
            args=args,
            train_dataset=ds,
            processing_class=_StubTokenizer(),
            parallelism_config=ParallelismConfig(),
        )
        model.zero_grad(set_to_none=True)
        loss = trainer._compute_loss_inner(model, batch)
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        outputs.append((loss.detach(), grads))

    (full_loss, full_grads), (chunk_loss, chunk_grads) = outputs
    torch.testing.assert_close(chunk_loss, full_loss, rtol=1e-4, atol=1e-5)
    for name, grad in full_grads.items():
        torch.testing.assert_close(chunk_grads[name], grad, rtol=1e-4, atol=1e-4, msg=name)


def test_exact_post_tokenization_balance_eom_protection_and_pp_guard(tmp_path):
    """Verify post-tokenization exact supervised token-mass conservation (accounting for negative EOS/EOM exclusion
    and heterogeneous group sizes), automatic <|eom|>/<|eot|>/</think> protection, and fail-loud PP rejection."""

    class _VarLenTokenizer(_StubTokenizer):
        def get_vocab(self):
            return {"<pad>": 0, "<bos>": 1, "<|eot|>": 2, "<|eom|>": 3, "</think>": 4}

        def __call__(self, text, **kwargs):
            def _enc(s):
                # Short pass => 3 tokens ending in EOS; long fail => 12 tokens with <|eom|> and <|eot|>
                n = max(2, len(str(s).split()))
                return [5] * n + [3, 2]

            if isinstance(text, list):
                return {"input_ids": [_enc(t) for t in text]}
            return {"input_ids": _enc(text)}

    tok = _VarLenTokenizer()
    ds = Dataset.from_dict(
        {
            "prompt": ["p1", "p2", "p3"],
            "completions": [
                ["a b", "w " * 14],
                ["x " * 14, "y " * 14, "z " * 14],
                ["m " * 14, "n " * 14],
            ],
            "rewards": [[1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0]],
        }
    )
    args = OfflineGRPOConfig(
        output_dir=str(tmp_path / "tokbal"),
        per_device_train_batch_size=1,
        max_prompt_length=16,
        max_completion_length=12,
        james_stein_baseline=True,
        james_stein_prior_strength=1.0,
        token_balance_neg_ratio=0.75,
        negative_exclude_eos=True,
        remove_unused_columns=False,
    )
    tokenized, _ = tokenize_offline_splits(ds, None, args, tok, None, None)
    stop_ids = {2, 3, 4}
    pos_mass = sum(
        (len(c) / float(g)) * a
        for c, g, a in zip(
            tokenized["completion_input_ids"], tokenized["group_size"], tokenized["advantage"], strict=True
        )
        if a > 0.0
    )
    neg_mass = sum(
        (sum(1 for t in c if t not in stop_ids) / float(g)) * (-a)
        for c, g, a in zip(
            tokenized["completion_input_ids"], tokenized["group_size"], tokenized["advantage"], strict=True
        )
        if a < 0.0
    )
    assert pos_mass > 0.0
    assert neg_mass == pytest.approx(0.75 * pos_mass, rel=1e-6)

    # Verify <|eom|> and </think> are auto-protected in OfflineGRPOTrainer._stop_token_ids
    cfg = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        eos_token_id=2,
        pad_token_id=0,
    )
    trainer = OfflineGRPOTrainer(
        model=Qwen2ForCausalLM(cfg),
        args=args,
        train_dataset=ds,
        processing_class=tok,
        parallelism_config=ParallelismConfig(),
    )
    assert {2, 3, 4}.issubset(trainer._stop_token_ids)

    # Pipeline parallelism must fail loud when fork_entropy_quantile or negative_exclude_eos is enabled.
    pp_cfg = types.SimpleNamespace(is_cp_mode=False, is_pp_mode=True)
    with pytest.raises(ValueError, match="pipeline parallelism"):
        OfflineGRPOTrainer(
            model=Qwen2ForCausalLM(cfg),
            args=args,
            train_dataset=ds,
            processing_class=tok,
            parallelism_config=pp_cfg,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
