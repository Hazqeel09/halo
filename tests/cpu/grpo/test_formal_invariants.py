#!/usr/bin/env python
"""Adversarial property-based verification of all formal invariants and fixed bug regressions across ForkTree-EB-GRPO,
token-mass conservation, vectorized fork-entropy credit, GL(r) gauge invariance, Ville e-values, and leak auditing."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.trainers.distillation.divergences import fork_shield_weights
from halo.trainers.distillation.martingale_governor import ConformalMartingaleGovernor
from halo.trainers.grpo.objective.confounder_advantages import (
    apply_concise_pass_preference,
    apply_token_mass_balance,
    balance_tokenized_advantages,
    compute_empirical_bayes_group_advantages,
    debias_group_rewards,
    extract_completion_confounders,
    fit_chamberlain_confounder_weights,
    score_offline_groups,
    select_ridge_alpha_loo_press,
)
from halo.trainers.grpo.objective.offline_loss import fork_entropy_credit_weights, pg_token_weights
from scripts.ft_meta.audit_contamination import (
    ContaminationAuditor,
    extract_structural_skeletons,
    is_post_cutoff_date,
    normalize_for_audit,
)
from scripts.ft_meta.build_v4_effort_rft_dataset import make_glimmer_row, split_think_trace, strip_markdown_noise
from scripts.ft_meta.build_v8_broad_corpus import (
    CreditBudgetLedger,
    compute_calibration_metrics,
    generate_atem_tool_dag_tasks,
    generate_deepsearch_grounding_tasks,
    generate_formal_logic_sat_tasks,
    generate_full_ifeval_21_tasks,
    is_text_self_contained,
    split_disjoint_train_dev_val,
    verify_split_isolation,
    verify_v8_completion,
)
from scripts.ft_meta.crawl_frontier_science import (
    extract_fykos_problems,
    extract_verifiable_items,
    strip_project_euler_html,
)
from scripts.ft_meta.eval_glimmer_suite import certify_paired, extract_boxed, math_equal
from scripts.ft_meta.fisher_epistasis_merge import (
    _svd_compress_low_rank_sum,
    fisher_pareto_merge_lora,
    is_muse_nope_layer,
    project_lora_nullspace,
    walsh_hadamard_epistasis,
)
from scripts.ft_meta.holdout_guard import HoldoutGuard, e_bh_discoveries
from scripts.ft_meta.openrouter_frontier_compiler import (
    OpenRouterBudgetLedger,
    sanitize_atomic_sdpo_hint,
    validate_compiled_verifier_item,
)
from scripts.ft_meta.whitecircle_policy_guard import (
    apply_policy_gate_with_diagnostic,
    validate_whitecircle_policy_file,
)


def _scalar_reference_fork_weights(
    entropies: torch.Tensor, mask: torch.Tensor, *, quantile: float, boost: float
) -> torch.Tensor:
    active = mask.to(torch.bool)
    weights = active.to(torch.float32)
    if boost <= 0.0:
        return weights
    ent = entropies.detach().float()
    for row in range(active.size(0)):
        row_active = active[row]
        if int(row_active.sum()) < 2:
            continue
        row_h = ent[row, row_active]
        thr = torch.quantile(row_h, quantile)
        is_fork = row_active & ((ent[row] > thr) if thr <= row_h.min() else (ent[row] >= thr))
        w_row = torch.where(is_fork, torch.full_like(weights[row], 1.0 + boost), weights[row])
        mean_w = w_row[row_active].mean().clamp(min=1e-9)
        weights[row] = torch.where(row_active, w_row / mean_w, torch.zeros_like(w_row))
    return weights


def test_invariant_1_token_mass_conservation_and_order_preservation_property():
    """Property I1 (regression for v2 6.25% collapse): across 150 random skewed splits, token-mass balance obeys
    sum_{A<0} L_i |A_i| <= alpha * sum_{A>0} L_i A_i, never alters positive A, preserves negative ordering, and zeroes
    pure-negative splits."""
    rng = np.random.default_rng(2026)
    for _trial in range(150):
        n_groups = int(rng.integers(2, 16))
        advs = []
        lens = []
        comps = []
        for _g in range(n_groups):
            g_sz = int(rng.integers(2, 7))
            a_g = rng.normal(loc=-0.4, scale=1.1, size=g_sz).tolist()
            l_g = rng.integers(1, 1025, size=g_sz).astype(float).tolist()
            advs.append(a_g)
            lens.append(l_g)
            comps.append(["x" * int(min(lv, 20)) for lv in l_g])
        alpha = float(rng.uniform(0.1, 1.5))
        bal, scale = apply_token_mass_balance(advs, comps, max_neg_ratio=alpha, lengths_by_group=lens)
        assert 0.0 <= scale <= 1.0 + 1e-12
        pos_before = sum(
            lv * a for ag, lg in zip(advs, lens, strict=True) for a, lv in zip(ag, lg, strict=True) if a > 0
        )
        pos_after = sum(
            lv * a for ag, lg in zip(bal, lens, strict=True) for a, lv in zip(ag, lg, strict=True) if a > 0
        )
        neg_after = sum(
            lv * (-a) for ag, lg in zip(bal, lens, strict=True) for a, lv in zip(ag, lg, strict=True) if a < 0
        )
        assert pos_after == pytest.approx(pos_before, rel=1e-12, abs=1e-12)
        assert neg_after <= alpha * pos_after + 1e-6
        for ag, bg in zip(advs, bal, strict=True):
            for a_raw, a_new in zip(ag, bg, strict=True):
                assert math.isfinite(a_new)
                if a_raw > 0:
                    assert a_new == pytest.approx(a_raw, rel=1e-12)
                elif a_raw < 0 and scale > 0:
                    assert a_new == pytest.approx(a_raw * scale, rel=1e-12)


def test_invariant_2_strict_outcome_dominance_and_negative_best_emphasis_non_inversion():
    """Property I2 (regression for Chamberlain/teacher inversion + all-fail best_completion_emphasis inversion):
    for any binary/tiered split and extreme confounders, passing rollouts strictly beat failing rollouts and
    best_completion_emphasis never makes an all-fail best completion more negative."""
    rng = np.random.default_rng(137)
    for _trial in range(100):
        n_groups = int(rng.integers(4, 14))
        comps = []
        rews = []
        tscores = []
        for _g in range(n_groups):
            g_sz = int(rng.integers(2, 6))
            r_g = rng.choice([0.0, 1.0], size=g_sz, p=[0.65, 0.35]).tolist()
            # Extreme adversarial surface confounders: long markdown-rich failures vs tiny passes
            c_g = [("word " * int(rng.integers(1, 800))) if r == 0.0 else "ok" for r in r_g]
            t_g = rng.normal(loc=0.0, scale=10.0, size=g_sz).tolist()
            comps.append(c_g)
            rews.append(r_g)
            tscores.append(t_g)
        advs, _diag = score_offline_groups(
            comps,
            rews,
            advantage_method="z_norm",
            best_completion_emphasis=2.0,
            confounder_debias=True,
            confounder_ridge_alpha=1.0,
            confounder_outcome_dominant=True,
            james_stein_baseline=True,
            james_stein_prior_strength=1.0,
            teacher_scores_by_group=tscores,
            teacher_tiebreak_weight=0.15,
            token_balance_neg_ratio=0.80,
        )
        for r_g, a_g in zip(rews, advs, strict=True):
            assert all(math.isfinite(x) and -10.0 <= x <= 10.0 for x in a_g)
            pos_a = [a for r, a in zip(r_g, a_g, strict=True) if r == 1.0]
            neg_a = [a for r, a in zip(r_g, a_g, strict=True) if r == 0.0]
            if pos_a and neg_a:
                assert min(pos_a) > max(neg_a)

    # Explicit counterexample regression: all-fail group with best_completion_emphasis > 1 must NOT push max-reward
    # completion more negative than worse failures!
    advs_cf, _, _ = compute_empirical_bayes_group_advantages(
        [[1.0, 1.0, 1.0, 1.0], [0.05, 0.0, 0.0, 0.0]],
        best_completion_emphasis=3.0,
        prior_strength=1.0,
        raw_rewards_by_group=[[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]],
    )
    assert advs_cf[1][0] > advs_cf[1][1]


def test_invariant_3_beta_binomial_shrinkage_strict_bounds_and_non_degeneracy():
    """Property I3 (regression for v1 JS under-shrinkage): Beta-Binomial shrinkage lies strictly in (0, 1) and
    produces nonzero advantages on all-pass and all-fail groups whenever split pass rate mu lies in (0, 1)."""
    rng = np.random.default_rng(7)
    for _trial in range(80):
        n_g = int(rng.integers(4, 20))
        p_true = float(rng.uniform(0.15, 0.85))
        rews = [rng.binomial(1, p_true, size=int(rng.integers(2, 6))).astype(float).tolist() for _ in range(n_g)]
        flat = [x for g in rews for x in g]
        if min(flat) == max(flat):
            continue
        prior = float(rng.uniform(0.5, 4.0))
        advs, shrink, mode = compute_empirical_bayes_group_advantages(
            rews, prior_strength=prior, raw_rewards_by_group=rews
        )
        assert mode == "beta_binomial"
        assert 0.0 < shrink < 1.0
        for g, a in zip(rews, advs, strict=True):
            assert all(math.isfinite(x) and -10.0 <= x <= 10.0 for x in a)
            if all(r == 1.0 for r in g):
                assert all(x > 0.0 for x in a)
            if all(r == 0.0 for r in g):
                assert all(x < 0.0 for x in a)


def test_invariant_4_vectorized_fork_entropy_weights_bit_exact_parity_and_mean_one():
    """Property I4 (100x faster zero-host-sync vectorization): vectorized fork_entropy_credit_weights matches
    scalar torch.quantile reference across 120 random edge-case batches (ties, constants, 0/1-token rows, negatives)."""
    torch.manual_seed(42)
    for trial in range(120):
        bsz = int(torch.randint(1, 9, (1,)).item())
        seq = int(torch.randint(1, 40, (1,)).item())
        ent = torch.randn(bsz, seq) * (10.0 if trial % 5 == 0 else 1.0)
        if trial % 4 == 0:
            ent[0] = 1.5  # constant-entropy row
        if trial % 6 == 0:
            ent = ent.round()  # heavy ties
        mask = torch.zeros(bsz, seq, dtype=torch.long)
        for b in range(bsz):
            n_act = 0 if (trial % 7 == 0 and b == 0) else int(torch.randint(1, seq + 1, (1,)).item())
            mask[b, :n_act] = 1
        q = float(torch.empty(1).uniform_(0.1, 0.95).item())
        boost = 0.0 if trial % 9 == 0 else float(torch.empty(1).uniform_(0.2, 4.0).item())
        vec = fork_entropy_credit_weights(ent, mask, quantile=q, boost=boost)
        ref = _scalar_reference_fork_weights(ent, mask, quantile=q, boost=boost)
        torch.testing.assert_close(vec, ref, rtol=1e-5, atol=1e-5)
        assert torch.isfinite(vec).all()
        assert (vec >= 0.0).all()
        assert (vec[mask == 0] == 0.0).all()
        for b in range(bsz):
            if mask[b].sum() > 0:
                assert vec[b, mask[b] == 1].mean().item() == pytest.approx(1.0, abs=1e-5)


def test_invariant_5_fisher_scale_invariance_and_glr_lora_gauge_invariance(tmp_path):
    """Property I5 (regression for 41.6x Fisher skew + Yang-Mills GL(r) gauge symmetry + Parseval WHT): scaling task
    Fishers by any positive constant leaves merged weights identical, and arbitrary G in GL(r) preserves spectral rank."""
    torch.manual_seed(11)
    d_out, d_in, r = 24, 20, 6
    a1, b1 = torch.randn(r, d_in) * 0.2, torch.randn(d_out, r) * 0.2
    a2, b2 = torch.randn(r, d_in) * 0.2, torch.randn(d_out, r) * 0.2
    f1 = torch.rand(d_out) + 0.05
    f2 = torch.rand(d_out) + 0.05

    d1, d2 = tmp_path / "e1", tmp_path / "e2"
    d1.mkdir()
    d2.mkdir()
    cfg = {"r": r, "lora_alpha": 12}
    (d1 / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (d2 / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    save_file({"m.lora_A.weight": a1, "m.lora_B.weight": b1}, str(d1 / "adapter_model.safetensors"))
    save_file({"m.lora_A.weight": a2, "m.lora_B.weight": b2}, str(d2 / "adapter_model.safetensors"))

    fp1_ref, fp2_ref = tmp_path / "f1_ref.safetensors", tmp_path / "f2_ref.safetensors"
    save_file({"m.lora_B.weight": f1}, str(fp1_ref))
    save_file({"m.lora_B.weight": f2}, str(fp2_ref))
    out_ref = tmp_path / "m_ref"
    fisher_pareto_merge_lora([d1, d2], [0.6, 0.4], out_ref, fisher_paths=[fp1_ref, fp2_ref], target_rank=r)
    st_ref = load_file(str(out_ref / "adapter_model.safetensors"))
    dw_ref = st_ref["m.lora_B.weight"] @ st_ref["m.lora_A.weight"]

    for idx, (s1, s2) in enumerate(((1e-9, 1e6), (1e7, 1e-8), (41.6, 1.0))):
        fp1, fp2 = tmp_path / f"f1_{idx}.safetensors", tmp_path / f"f2_{idx}.safetensors"
        save_file({"m.lora_B.weight": f1 * s1}, str(fp1))
        save_file({"m.lora_B.weight": f2 * s2}, str(fp2))
        out_i = tmp_path / f"m_{idx}"
        fisher_pareto_merge_lora([d1, d2], [0.6, 0.4], out_i, fisher_paths=[fp1, fp2], target_rank=r)
        st_i = load_file(str(out_i / "adapter_model.safetensors"))
        torch.testing.assert_close(st_i["m.lora_B.weight"] @ st_i["m.lora_A.weight"], dw_ref, rtol=1e-4, atol=1e-5)

    # Walsh-Hadamard epistasis energy fractions always sum to 1.0 on non-constant landscapes
    scores = {(0, 0): 0.70, (1, 0): 0.74, (0, 1): 0.73, (1, 1): 0.81}
    wht = walsh_hadamard_epistasis(scores, n_experts=2)
    assert sum(wht["order_energy_fraction"].values()) == pytest.approx(1.0, abs=1e-9)
    assert wht["pairwise_synergy"]["expert_0x1"] == pytest.approx(0.04, abs=1e-9)

    # Exact GL(r) gauge invariance of thin-QR spectral effective rank and Frobenius norm
    def _qr_spec(b_m: torch.Tensor, a_m: torch.Tensor) -> tuple[float, float]:
        _, rb = torch.linalg.qr(b_m.double(), mode="reduced")
        _, ra = torch.linalg.qr(a_m.double().T, mode="reduced")
        sv = torch.linalg.svdvals(rb @ ra.T)
        e = sv * sv
        p = (e / e.sum()).clamp(min=1e-18)
        return float(e.sum().sqrt().item()), math.exp(float(-(p * p.log()).sum().item()))

    norm0, erank0 = _qr_spec(b1, a1)
    for _ in range(30):
        g_mat = torch.randn(r, r) + 2.5 * torch.eye(r)
        g_inv = torch.linalg.inv(g_mat)
        norm_g, erank_g = _qr_spec(b1 @ g_mat, g_inv @ a1)
        assert norm_g == pytest.approx(norm0, rel=1e-5)
        assert erank_g == pytest.approx(erank0, rel=1e-5)


def test_invariant_6_ville_supermartingale_validity_and_governor_nan_non_dilution():
    """Property I6 (regression for martingale 0.0 dilution + Ville validity): GRAPA e-values control Type-I error <=
    alpha across 600 null Monte Carlo trials, and ConformalMartingaleGovernor ignores NaN batches without dilution."""
    rng = np.random.default_rng(99)
    false_alarms = 0
    n_mc = 600
    alpha = 0.05
    for _ in range(n_mc):
        # Null H0: candidate and baseline have identical success probability p
        p = float(rng.uniform(0.2, 0.8))
        a = rng.binomial(1, p, size=120).tolist()
        b = rng.binomial(1, p, size=120).tolist()
        if certify_paired(a, b, seed=1)["grapa_e_value"] >= (1.0 / alpha):
            false_alarms += 1
    # Under Ville's inequality E[E] <= 1 => P(E >= 20) <= 0.05 (allow tiny finite-sample binomial slack <= 0.07)
    assert false_alarms / float(n_mc) <= 0.07

    # e-BH validity on mixed null + strong discovery
    ebh = e_bh_discoveries({"null1": 0.8, "null2": 1.2, "real": 120.0}, alpha=0.05)
    assert ebh["discoveries"] == ["real"]

    # Regression: NaN (unshielded) updates must leave ConformalMartingaleGovernor state bit-identical (no 0.0 dilution)
    gov = ConformalMartingaleGovernor(alpha=0.1, warmup_steps=3)
    for step in range(4):
        gov.observe(step, 0.75)
    damp0, logm0 = gov.damping, gov.log_m
    gov.observe(4, float("nan"))
    gov.observe(5, 0.75)  # commits step 4 (all-NaN => skipped without diluting!)
    assert gov.damping == damp0
    assert gov.log_m == logm0
    assert 0.0 < gov.damping <= 1.0


def test_invariant_7_and_8_math_equal_contamination_idempotence_and_holdout_budget(tmp_path):
    """Properties I7 & I8 (regressions for math_equal 42\\% / implicit mul, TheoremQA<->MMLU-Pro leak, and
    HoldoutGuard .entries + hard query budget)."""
    pairs = [
        (r"2\pi", r"2*\pi"),
        (r"3\sqrt{2}", r"\sqrt{18}"),
        (r"\frac12", "0.5"),
        ("1{,}000", "1000"),
        ("42\\%", "42"),
        ("42%", "42"),
        (r"\mathbf{17}", "17"),
    ]
    for lhs, rhs in pairs:
        assert math_equal(lhs, lhs)
        assert math_equal(lhs, rhs)
        assert math_equal(rhs, lhs)
    assert math_equal("x = 42", "42")
    assert math_equal("y = \\frac{3}{4}", "0.75")

    # ContaminationAuditor idempotence: scrubbing ALWAYS leaves 0 exact, 0 13-gram, 0 5-gram matches
    sealed = [
        ("MMLU-Pro:test", "Suppose there are 100 identical firms in a perfectly competitive industry with cost c(q).")
    ]
    aud = ContaminationAuditor(sealed)
    in_p = tmp_path / "raw.jsonl"
    out_p = tmp_path / "clean.jsonl"
    in_p.write_text(
        '{"problem": "Suppose there are 100 identical firms in a perfectly competitive industry with cost c(q)."}\n'
        '{"problem": "Find the chromatic polynomial of a complete bipartite graph K_{3,4} cleanly."}\n',
        encoding="utf-8",
    )
    before = aud.audit_jsonl(in_p, gram5_threshold=0.40, scrub_output=out_p)
    after = aud.audit_jsonl(out_p, gram5_threshold=0.40)
    assert before["contaminated_rows"] == 1
    assert after["contaminated_rows"] == 0 and after["clean_rows"] == 1

    # HoldoutGuard .entries property + strict budget enforcement
    guard = HoldoutGuard(tmp_path / "ledger.jsonl", max_sealed_queries=2, alpha=0.05)
    guard.record_sealed_comparison(
        candidate_name="m1", baseline_name="base", benchmark_outcomes={"b": ([1, 1], [0, 1])}
    )
    guard.record_sealed_comparison(
        candidate_name="m2", baseline_name="base", benchmark_outcomes={"b": ([1, 0], [0, 1])}
    )
    assert len(guard.entries) == 2
    with pytest.raises(RuntimeError, match="budget exhausted"):
        guard.record_sealed_comparison(
            candidate_name="m3", baseline_name="base", benchmark_outcomes={"b": ([1, 1], [0, 0])}
        )

    # Multi-source Firecrawl parser regression checks (FYKOS PDF, Rosalind unfenced, Project Euler clean vs file/img)
    fykos_md = (
        "## Problem 12 Orbital Resonance\n5 points\n\n"
        "_Find the exact orbital period in seconds of a probe circling an asteroid of mass $M = 10^{12}\\,\\text{kg}$ "
        "at orbital radius $R = 500\\,\\text{m}$ around its center._\n\n"
        "Using Kepler's law we simplify the expression and obtain $T \\approx 4.86 \\cdot 10^4$ s."
    )
    fykos_items = extract_fykos_problems(fykos_md, domain="physics_brawl_2025", source_url="https://fykos.cz/2025.pdf")
    assert len(fykos_items) == 1 and fykos_items[0]["answer"] == "4.86e4"

    ros_md = (
        "### Problem\n"
        + ("Given a DNA string s of length at most 1000 nt, return four integers counting A C G T. " * 2)
        + "\n### Sample Dataset\n    AGCTTTTCATTCTGACTGCAACGGGCAATATGTCTCTGTGTGGATTAAAAAAAGAGTGTCTGATAGCAGC\n"
        + "### Sample Output\n    20 12 17 21\n### Extra Information\nignored"
    )
    ros_items = extract_verifiable_items(ros_md, domain="bio_comp", source_url="https://rosalind.info/problems/dna/")
    assert len(ros_items) == 1 and ros_items[0]["answer"] == "20 12 17 21"

    assert strip_project_euler_html("<p>Find the sum of all multiples of $3$ or $5$ below $1000$.</p>") is not None
    assert strip_project_euler_html("<p>Using the text file p022_names.txt, compute the total name score.</p>") is None
    assert strip_project_euler_html("<p>In the diagram shown below, <img src='x.png'/> find the area.</p>") is None


def test_grapa_order_invariance_and_ville_null_calibration(tmp_path) -> None:
    """Formal Invariant I9: order-invariant baseline-conditioned GRAPA e-values satisfy Ville's inequality
    under H0 and are strictly invariant to adversarial item/benchmark reordering."""
    rng = np.random.default_rng(2026)
    n = 160
    a = [1] * 25 + [0] * 10 + [1] * 60 + [0] * 65
    b = [0] * 25 + [1] * 10 + [1] * 60 + [0] * 65
    ids = [f"q_{i}" for i in range(n)]
    ref = certify_paired(a, b, seed=42, item_ids=ids)
    # Adversarially reorder (losses first, then ties, then wins; plus 10 random permutations)
    for perm in [list(reversed(range(n)))] + [rng.permutation(n).tolist() for _ in range(10)]:
        got = certify_paired([a[i] for i in perm], [b[i] for i in perm], seed=42, item_ids=[ids[i] for i in perm])
        assert got["grapa_e_value"] == ref["grapa_e_value"]
        assert got["log_grapa_e"] == ref["log_grapa_e"]
        assert got["mcnemar_p_two_sided"] == ref["mcnemar_p_two_sided"]

    # HoldoutGuard pooled certification is invariant to benchmark dictionary insertion order
    g1 = HoldoutGuard(tmp_path / "l1.jsonl", max_sealed_queries=1, alpha=0.05)
    g2 = HoldoutGuard(tmp_path / "l2.jsonl", max_sealed_queries=1, alpha=0.05)
    e1 = g1.record_sealed_comparison(
        candidate_name="c", baseline_name="b", benchmark_outcomes={"math": (a[:80], b[:80]), "code": (a[80:], b[80:])}
    )
    e2 = g2.record_sealed_comparison(
        candidate_name="c", baseline_name="b", benchmark_outcomes={"code": (a[80:], b[80:]), "math": (a[:80], b[:80])}
    )
    assert e1["pooled_all"]["grapa_e_value"] == e2["pooled_all"]["grapa_e_value"]

    # Ville's inequality null calibration: E[E_n] <= 1 and P(E_n >= 20) <= 0.05 across 400 null paths
    null_e = []
    for s in range(400):
        p = float(rng.uniform(0.15, 0.85))
        aa = (rng.random(100) < p).astype(int).tolist()
        bb = (rng.random(100) < p).astype(int).tolist()
        null_e.append(certify_paired(aa, bb, seed=s)["grapa_e_value"])
    assert float(np.mean(null_e)) < 1.15
    assert float(np.mean(np.asarray(null_e) >= 20.0)) <= 0.05


def test_math_equal_physics_and_neginf_entropy_regressions() -> None:
    """Turn discovered false-negative physics verifier bugs and top_p -inf entropy NaN into permanent regression tests."""
    # Complex LHS equations, \approx prefixes, LaTeX scientific notation, and trailing physical units
    assert math_equal(r"V_{2}/V_{1} = 4.5", "4.5")
    assert math_equal(r"\approx 7.5", "7.5")
    assert math_equal(r"T \approx 4.86 \cdot 10^4\,\text{s}", "4.86e4")
    assert math_equal(r"7.5\,\text{m/s}", "7.5")
    assert math_equal("1.46", "1.47", rel_tol=0.02)
    assert not math_equal("1.46", "1.47")  # Strict default 1e-6 for MATH-500 / AIME!
    # Anti-false-positive guards: algebraic expressions with extra terms MUST NOT match numeric gold
    assert not math_equal("4.5x + 1", "4.5")
    assert not math_equal("4.5 + 2", "4.5")
    assert not math_equal("x = 2, y = 3", "3")

    # Safe Shannon entropy on -inf-masked logits (e.g. top_p=0.95) never produces NaN
    logits = torch.tensor(
        [[2.0, 1.0, float("-inf"), float("-inf")], [0.0, float("-inf"), float("-inf"), float("-inf")]]
    )
    lp = torch.log_softmax(logits, dim=-1)
    p = lp.exp()
    ent = -torch.where(p > 0, p * lp, torch.zeros_like(lp)).sum(dim=-1)
    assert torch.isfinite(ent).all()
    assert float(ent[1]) == pytest.approx(0.0, abs=1e-6)
    p0 = math.exp(2.0) / (math.exp(2.0) + math.exp(1.0))
    p1 = 1.0 - p0
    assert float(ent[0]) == pytest.approx(-(p0 * math.log(p0) + p1 * math.log(p1)), abs=1e-5)

    # Effort-Calibrated RFT trace splitting and markdown sanitization invariants
    assert split_think_trace("<think>\nStep 1: x=2.\n</think>\nFinal: \\boxed{2}") == (
        "Step 1: x=2.",
        "Final: \\boxed{2}",
    )
    assert split_think_trace("no think tags at all") is None
    assert split_think_trace("<think>a</think>nested </think> leak") is None
    assert strip_markdown_noise("![](https://x/a.png) A [string](https://rosalind.info/g) is ok.") == "A string is ok."
    row = make_glimmer_row(
        user_prompt="Solve 2+2",
        content="\\boxed{4}",
        reasoning_content="2+2=4",
        reasoning_effort="low",
        domain="math",
        source="unit",
    )
    assert row["reasoning_effort"] == "low"
    assert row["messages"][1]["reasoning_content"] == "2+2=4"
    assert row["messages"][1]["content"] == "\\boxed{4}"


def test_invariant_10_rlvr_truncation_never_rewards_bloat_and_concise_pass_dominates():
    """Property I10 (regression for v5 negative-beta Chamberlain inversion): when failing RLVR rollouts truncate and
    are longer than passing rollouts (beta_log_len < 0), outcome-dominant debiasing MUST NOT reward longer passes,
    and concise_pass_weight strictly prefers concise passes inside mixed & all-pass groups without flipping outcomes."""
    # Real-world RLVR truncation regime: failing rollouts are 500 words (truncated), passes are 20 or 120 words
    comps: list[list[str]] = []
    rews: list[list[float]] = []
    for g in range(20):
        concise_pass = f"Clean {g} " + " ".join(f"p{i}" for i in range(20))
        bloated_pass = f"Ramble {g} " + " ".join(f"r{i}" for i in range(140))
        long_fail_1 = f"TruncA {g} " + " ".join(f"f{i}" for i in range(420))
        long_fail_2 = f"TruncB {g} " + " ".join(f"q{i}" for i in range(520))
        comps.append([concise_pass, bloated_pass, long_fail_1, long_fail_2])
        rews.append([1.0, 1.0, 0.0, 0.0])
    # Also include an all-pass group and an all-fail group
    comps.append(["short ok " + "a " * 15, "medium ok " + "b " * 60, "long ok " + "c " * 200, "huge ok " + "d " * 350])
    rews.append([1.0, 1.0, 1.0, 1.0])
    comps.append(["short bad", "long bad " + "x " * 300, "med bad " + "y " * 80, "huge bad " + "z " * 400])
    rews.append([0.0, 0.0, 0.0, 0.0])

    z_by_g = extract_completion_confounders(comps)
    raw_beta, _, _ = fit_chamberlain_confounder_weights(rews, z_by_g, ridge_alpha=1.0)
    assert raw_beta[0] < -0.1  # Confirmed negative empirical length correlation!
    cleaned, eff_beta, _, eff_var, tier_gap = debias_group_rewards(
        rews, z_by_g, ridge_alpha=1.0, outcome_dominant=True
    )
    assert tier_gap == pytest.approx(1.0)
    assert eff_beta[0] == pytest.approx(0.0)  # Clamped effective beta accurately reported in diagnostics!
    assert eff_var >= 0.0
    # Regression guard: bloated_pass MUST NOT beat concise_pass when beta_log_len < 0!
    for g in range(20):
        assert cleaned[g][0] >= cleaned[g][1] - 1e-12
        assert min(cleaned[g][0], cleaned[g][1]) > max(cleaned[g][2], cleaned[g][3]) + 0.45

    # Now enable concise_pass_weight=0.15 alongside full EB-CGRPO
    advs, diag = score_offline_groups(
        comps,
        rews,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        confounder_debias=True,
        confounder_ridge_alpha=1.0,
        confounder_outcome_dominant=True,
        james_stein_baseline=True,
        james_stein_prior_strength=1.0,
        concise_pass_weight=0.15,
        token_balance_neg_ratio=0.65,
    )
    assert diag.concise_pass_applied is True
    for g in range(20):
        assert advs[g][0] > advs[g][1], f"Concise pass must strictly beat bloated pass in group {g}: {advs[g]}"
        assert min(advs[g][0], advs[g][1]) > max(advs[g][2], advs[g][3])
    # All-pass group: strictly decreasing advantage with length
    assert advs[20][0] > advs[20][1] > advs[20][2] > advs[20][3]
    # All-fail group: apply_concise_pass_preference leaves failing rewards bit-for-bit untouched (zero short-fail bonus!)
    concise_only = apply_concise_pass_preference(
        cleaned, comps, rews, weight=0.15, outcome_dominant=True, tier_gap=1.0
    )
    assert max(advs[21]) < 0.0
    assert concise_only[21] == cleaned[21]
    assert concise_only[20][0] > concise_only[20][1] > concise_only[20][2] > concise_only[20][3]

    # Config validation: combined teacher + concise weight > 0.20 and silent no-op advantage_method + JS refused
    with pytest.raises(ValueError, match="exceeds 0.20"):
        OfflineGRPOConfig(output_dir="/tmp/t", teacher_tiebreak_weight=0.15, concise_pass_weight=0.10)
    with pytest.raises(ValueError, match="concise_pass_weight"):
        OfflineGRPOConfig(output_dir="/tmp/t", concise_pass_weight=0.25)
    with pytest.raises(ValueError, match="advantage_method"):
        OfflineGRPOConfig(output_dir="/tmp/t", james_stein_baseline=True, advantage_method="z_norm")


def test_invariant_11_empty_groups_and_holdout_guard_edge_cases(tmp_path):
    """Property I11: empty completion groups never crash confounder stacking, HoldoutGuard / e-BH enforce strict
    invariants, audit_contamination strips v6/v7 code wrappers, and extract_boxed preserves decimals."""
    # Empty completion groups inside non-empty batch must not raise np.vstack([]) ValueError
    z_empty = extract_completion_confounders([[], []])
    assert len(z_empty) == 2
    assert all(z.shape == (0, 4) for z in z_empty)
    advs_empty, diag_empty = score_offline_groups(
        [[], []],
        [[], []],
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        confounder_debias=True,
        confounder_ridge_alpha=1.0,
        confounder_outcome_dominant=True,
        james_stein_baseline=True,
        james_stein_prior_strength=1.0,
        concise_pass_weight=0.15,
        token_balance_neg_ratio=0.65,
    )
    assert advs_empty == [[], []]
    assert diag_empty.n_completions == 0

    # HoldoutGuard and e_bh_discoveries must reject invalid alpha, NaN, Inf, negative e-values, and ledger tampering
    assert e_bh_discoveries({}, alpha=0.05)["n_discoveries"] == 0
    with pytest.raises(ValueError, match="alpha"):
        HoldoutGuard(tmp_path / "bad.jsonl", max_sealed_queries=4, alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        HoldoutGuard(tmp_path / "bad.jsonl", max_sealed_queries=4, alpha=1.2)
    with pytest.raises(ValueError, match="finite and >= 0"):
        e_bh_discoveries({"math": float("nan"), "code": 5.0}, alpha=0.05)
    with pytest.raises(ValueError, match="finite and >= 0"):
        e_bh_discoveries({"math": -1.0, "code": 5.0}, alpha=0.05)
    with pytest.raises(ValueError, match="finite and >= 0"):
        e_bh_discoveries({"math": float("inf")}, alpha=0.05)

    ledger = tmp_path / "guard.jsonl"
    g1 = HoldoutGuard(ledger, max_sealed_queries=2, alpha=0.05)
    with pytest.raises(ValueError, match="binary 0/1"):
        g1.record_sealed_comparison(candidate_name="a", baseline_name="b", benchmark_outcomes={"m": ([0, 2], [0, 1])})
    g1.record_sealed_comparison(candidate_name="a", baseline_name="b", benchmark_outcomes={"m": ([1, 0], [0, 0])})
    g_tamper = HoldoutGuard(ledger, max_sealed_queries=10, alpha=0.05)
    with pytest.raises(RuntimeError, match="ledger mismatch"):
        g_tamper.record_sealed_comparison(
            candidate_name="c", baseline_name="b", benchmark_outcomes={"m": ([1, 1], [0, 0])}
        )

    # audit_contamination strips v6/v7 Python wrappers cleanly and extract_boxed keeps decimal answers
    v6_code = (
        "Write a clean, self-contained Python solution for the following task. "
        "Put your complete Python code inside a single ```python ... ``` code block.\n\ndef foo(x): return x + 1"
    )
    assert normalize_for_audit(v6_code) == "def foo(x): return x + 1"
    assert extract_boxed("Therefore the final answer is 3.14159.") == "3.14159"


def _scalar_reference_fork_shield(
    h_stu: torch.Tensor,
    h_tea: torch.Tensor,
    mask: torch.Tensor,
    *,
    quantile: float,
    min_drop: float = 0.0,
    floor: float = 0.0,
    row_apply_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    active = mask.to(torch.bool)
    weights = active.to(torch.float32)
    shielded = torch.zeros_like(active)
    hs = h_stu.detach().float()
    ht = h_tea.detach().float()
    eligible = (
        torch.ones(active.size(0), dtype=torch.bool, device=active.device)
        if row_apply_mask is None
        else row_apply_mask.to(dtype=torch.bool, device=active.device)
    )
    for row in range(active.size(0)):
        if not bool(eligible[row]):
            continue
        row_active = active[row]
        count = int(row_active.sum())
        if count < 2:
            continue
        row_h = hs[row, row_active]
        thr = torch.quantile(row_h, quantile)
        is_high = row_active & ((hs[row] > thr) if thr <= row_h.min() else (hs[row] >= thr))
        is_col = is_high & ((hs[row] - ht[row]) > min_drop)
        if int(is_col.sum()) >= count and floor == 0.0:
            min_idx = row_active.nonzero(as_tuple=False).squeeze(-1)[row_h.argmin()]
            is_col[min_idx] = False
        shielded[row] = is_col
        weights[row] = torch.where(is_col, torch.full_like(weights[row], float(floor)), weights[row])
    act_c = active.sum(dtype=torch.float32)
    sh_c = shielded.sum(dtype=torch.float32)
    ex_m = active & ~shielded
    ex_c = ex_m.sum(dtype=torch.float32)
    zero = act_c.new_tensor(0.0)
    return weights, {
        "opd_fork_shield_frac": sh_c / act_c.clamp(min=1.0),
        "opd_fork_h_stu": hs[shielded].mean() if int(sh_c) > 0 else zero,
        "opd_fork_h_tea": ht[shielded].mean() if int(sh_c) > 0 else zero,
        "opd_exec_h_stu": hs[ex_m].mean() if int(ex_c) > 0 else zero,
    }


def test_invariant_12_exact_nnls_ridge_kkt_optimality_and_multitier_dominance():
    """Property I12 (regression for collinear post-hoc clamp variance explosion): exact NNLS-ridge guarantees beta >= 0,
    zero KKT violation, non-increasing residual variance, strict objective dominance over post-hoc max(beta, 0), and
    zero pass/fail ordering inversions across 2..8 discrete and bimodal reward tiers."""
    rng = np.random.default_rng(2026)
    # 1. Explicit collinear counterexample where post-hoc max(beta, 0) explodes residual variance (> 1.0x r_var)
    z_col, r_col = [], []
    for _ in range(50):
        z0 = rng.normal(0.0, 1.0, size=4)
        z3 = 0.96 * z0 + rng.normal(0.0, 0.28, size=4)
        z_mat = np.column_stack([z0, rng.normal(0.0, 1.0, size=4), rng.normal(0.0, 1.0, size=4), z3])
        r = (-0.6 * z0 + 0.35 * z3 + rng.normal(0.0, 0.05, size=4) > 0.0).astype(float)
        z_col.append(z_mat)
        r_col.append(r.tolist())
    raw_b, _, _ = fit_chamberlain_confounder_weights(r_col, z_col, ridge_alpha=0.5)
    _, nnls_b, _, nnls_vr, _ = debias_group_rewards(r_col, z_col, ridge_alpha=0.5, outcome_dominant=True)
    zt = np.vstack([z - z.mean(axis=0, keepdims=True) for z in z_col])
    rt = np.concatenate([np.asarray(r) - np.mean(r) for r in r_col])
    r_var = float(np.dot(rt, rt))
    gram = zt.T @ zt + 0.5 * np.eye(4)
    rhs = zt.T @ rt
    posthoc_b = np.maximum(raw_b, 0.0)
    posthoc_obj = 0.5 * float(np.dot(rt - zt @ posthoc_b, rt - zt @ posthoc_b)) + 0.25 * float(
        np.dot(posthoc_b, posthoc_b)
    )
    nnls_obj = 0.5 * float(np.dot(rt - zt @ nnls_b, rt - zt @ nnls_b)) + 0.25 * float(np.dot(nnls_b, nnls_b))
    assert np.all(nnls_b >= -1e-12)
    assert nnls_obj <= posthoc_obj + 1e-12
    assert float(np.dot(rt - zt @ nnls_b, rt - zt @ nnls_b)) <= r_var + 1e-12
    assert nnls_vr >= 0.0
    grad = gram @ nnls_b - rhs
    for j in range(4):
        if nnls_b[j] > 1e-10:
            assert abs(grad[j]) < 1e-9
        else:
            assert grad[j] >= -1e-9

    # 2. Multi-tier outcome dominance across 100 random 2..8-tier splits under full EB-CGRPO + teacher + concise
    for _trial in range(100):
        n_tiers = int(rng.choice([2, 3, 4, 5, 8]))
        tiers = np.linspace(0.0, float(rng.choice([1.0, 5.0, 50.0])), n_tiers)
        n_g = int(rng.integers(5, 14))
        comps, rews, tscores = [], [], []
        for _ in range(n_g):
            g = int(rng.integers(2, 7))
            r_g = rng.choice(tiers, size=g).tolist()
            c_g = [("tok " * int(rng.integers(1, 300))) for _ in range(g)]
            t_g = rng.normal(0.0, 15.0, size=g).tolist()
            comps.append(c_g)
            rews.append(r_g)
            tscores.append(t_g)
        w_t = float(rng.uniform(0.0, 0.10))
        w_c = float(rng.uniform(0.0, 0.20 - w_t))
        advs, _ = score_offline_groups(
            comps,
            rews,
            advantage_method="z_norm",
            best_completion_emphasis=float(rng.choice([0.0, 2.0])),
            confounder_debias=True,
            confounder_ridge_alpha=1.0,
            confounder_outcome_dominant=True,
            james_stein_baseline=True,
            james_stein_prior_strength=float(rng.choice([0.0, 0.5, 2.0])),
            teacher_scores_by_group=tscores if w_t > 0 else None,
            teacher_tiebreak_weight=w_t,
            concise_pass_weight=w_c,
            token_balance_neg_ratio=float(rng.choice([0.0, 0.65, 1.0])),
        )
        for r_g, a_g in zip(rews, advs, strict=True):
            for i in range(len(r_g)):
                for j in range(len(r_g)):
                    if r_g[i] > r_g[j] + 1e-9:
                        assert a_g[i] > a_g[j]


def test_invariant_13_post_tokenization_balance_and_pg_token_weights_conservation():
    """Property I13 (regression for group_rows grpo/empty/stop-only bugs & negative_exclude_eos x fork_entropy
    mean-1 violation): post-tokenization balance obeys exact conservation across dapo/dr_grpo/grpo, and
    pg_token_weights excludes negative stops BEFORE mean-1 fork normalization so row weight sums equal eff_len."""
    rng = np.random.default_rng(314)
    stop_set = frozenset({2, 3})
    for loss_type in ("dapo", "dr_grpo", "grpo"):
        for use_stop in (False, True):
            stops = stop_set if use_stop else frozenset()
            for _trial in range(30):
                n_rows = int(rng.integers(3, 18))
                advs = rng.normal(loc=-0.3, scale=1.2, size=n_rows).tolist()
                g_sizes = rng.integers(1, 9, size=n_rows).tolist()
                c_ids = []
                for idx in range(n_rows):
                    if idx == 0:
                        c_ids.append([])  # Empty completion -> 0 mass
                    elif idx == 1:
                        c_ids.append([2, 3])  # Stop-only completion -> 0 negative mass when stop excluded
                    else:
                        ln = int(rng.integers(2, 24))
                        c_ids.append(rng.integers(4, 50, size=ln).tolist() + [3, 2])
                ratio = float(rng.uniform(0.2, 1.2))
                bal, sc, pos_m, neg_m = balance_tokenized_advantages(
                    advs, c_ids, g_sizes, max_neg_ratio=ratio, loss_type=loss_type, stop_ids=stops
                )
                assert 0.0 <= sc <= 1.0 + 1e-12
                _, _, pos_after, neg_after = balance_tokenized_advantages(
                    bal, c_ids, g_sizes, max_neg_ratio=ratio, loss_type=loss_type, stop_ids=stops
                )
                assert pos_after == pytest.approx(pos_m, rel=1e-12, abs=1e-12)
                assert neg_after <= ratio * pos_after + 1e-7
                for a0, a1 in zip(advs, bal, strict=True):
                    if a0 > 0.0:
                        assert a1 == pytest.approx(a0, rel=1e-12)
                    elif a0 < 0.0:
                        assert a1 == pytest.approx(a0 * sc, rel=1e-12)

    # Zero-length negative row in apply_token_mass_balance contributes 0 mass (and negative length is rejected)
    bal_z, sc_z = apply_token_mass_balance(
        [[1.0, -50.0]], [["ok", ""]], max_neg_ratio=0.5, lengths_by_group=[[4.0, 0.0]]
    )
    assert sc_z == pytest.approx(1.0)
    assert bal_z == [[1.0, -50.0]]
    with pytest.raises(ValueError, match="lengths_by_group"):
        apply_token_mass_balance([[1.0, -1.0]], [["a", "b"]], max_neg_ratio=0.5, lengths_by_group=[[4.0, -1.0]])

    # Exact row-mean-1 & eff_len sum conservation for pg_token_weights with negative_exclude_eos + fork_entropy
    torch.manual_seed(77)
    stop_t = torch.tensor([2, 3], dtype=torch.long)
    for _trial in range(60):
        bsz, seq = int(torch.randint(2, 8, (1,)).item()), int(torch.randint(4, 24, (1,)).item())
        ids = torch.randint(4, 40, (bsz, seq))
        ids[:, -1] = 2  # EOS at end
        ids[0, -2] = 3  # </think> / <|eom|>
        mask = torch.ones(bsz, seq, dtype=torch.long)
        mask[-1, :] = 0  # 0-active-token row -> must never emit NaN
        adv = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(bsz)])
        ent = torch.randn(bsz, seq)
        ent[:, -1] = 100.0  # Adversarial high-entropy EOS trying to steal the fork slot on negative rows!
        w = pg_token_weights(ids, mask, adv, ent, fork_entropy_quantile=0.75, fork_entropy_boost=2.0, stop_ids=stop_t)
        assert w is not None and torch.isfinite(w).all()
        neg_stop = (adv < 0).unsqueeze(1) & torch.isin(ids, stop_t)
        eff = mask.bool() & ~neg_stop
        assert (w[neg_stop] == 0.0).all()
        assert (w[~mask.bool()] == 0.0).all()
        for b in range(bsz):
            n_eff = int(eff[b].sum())
            if n_eff > 0:
                assert w[b, eff[b]].mean().item() == pytest.approx(1.0, abs=1e-5)
                assert w[b].sum().item() == pytest.approx(float(n_eff), abs=1e-4)
            if adv[b] > 0 and mask[b, -1] == 1:
                assert w[b, -1].item() > 0.0  # Positive stop tokens stay protected!


def test_invariant_14_conformal_martingale_ville_validity_and_vectorized_fork_shield_parity():
    """Property I14 (regression for LOO warmup supermartingale violation & fork_shield host-sync loop):
    strictly post-warmup mid-rank ConformalMartingaleGovernor satisfies Ville's inequality across continuous,
    heavy-tail, constant, and discrete-tie nulls while retaining collapse power; vectorized fork_shield_weights
    matches scalar reference across 80 adversarial batches with zero NaN on inactive Inf."""
    rng = np.random.default_rng(12345)
    alpha = 0.05
    for dist_kind in ("normal", "heavy_tail", "discrete_ties"):
        n_mc = 400
        exceed = 0
        final_ms = []
        for _ in range(n_mc):
            gov = ConformalMartingaleGovernor(alpha=alpha, warmup_steps=2)
            for t in range(45):
                if dist_kind == "normal":
                    x = float(rng.normal(0.5, 0.1))
                elif dist_kind == "heavy_tail":
                    x = float(rng.standard_cauchy())
                else:
                    x = float(rng.choice([0.0, 1.0], p=[0.85, 0.15]))
                gov.observe(t, x)
            gov.flush()
            final_ms.append(math.exp(min(gov.log_m, 50.0)))
            if gov.log_max_m >= gov.log_threshold:
                exceed += 1
        assert exceed / float(n_mc) <= 0.075, f"{dist_kind}: Type-I rate {exceed / n_mc:.4f} exceeded Ville bound"
        assert float(np.mean(final_ms)) <= 1.20, (
            f"{dist_kind}: E[M_T]={np.mean(final_ms):.3f} violated supermartingale"
        )

    # Constant stationary series MUST hold exact log_m == 0.0 and damping == 1.0 forever
    gov_const = ConformalMartingaleGovernor(alpha=0.05, warmup_steps=3)
    for t in range(40):
        gov_const.observe(t, 0.75)
    gov_const.flush()
    assert gov_const.log_m == pytest.approx(0.0, abs=1e-12)
    assert gov_const.damping == pytest.approx(1.0, abs=1e-12)

    # Vectorized zero-host-sync fork_shield_weights parity across 80 random edge-case batches
    torch.manual_seed(321)
    for trial in range(80):
        b = int(torch.randint(1, 8, (1,)).item())
        t = int(torch.randint(1, 32, (1,)).item())
        hs = torch.randn(b, t) * (5.0 if trial % 5 == 0 else 1.0)
        ht = hs - torch.randn(b, t) * 1.5
        if trial % 4 == 0:
            hs[0] = 2.0
        if trial % 6 == 0:
            hs = hs.round()
        m = torch.zeros(b, t, dtype=torch.long)
        for r_i in range(b):
            n_a = 0 if (trial % 7 == 0 and r_i == 0) else int(torch.randint(1, t + 1, (1,)).item())
            m[r_i, torch.randperm(t)[:n_a]] = 1
        row_m = None if trial % 3 == 0 else (torch.rand(b) > 0.4)
        q = float(torch.empty(1).uniform_(0.0, 0.95).item())
        md = float(torch.empty(1).uniform_(-2.0, 1.0).item())
        fl = 0.0 if trial % 2 == 0 else float(torch.empty(1).uniform_(0.05, 0.5).item())
        w_vec, m_vec = fork_shield_weights(hs, ht, m, quantile=q, min_drop=md, floor=fl, row_apply_mask=row_m)
        w_ref, m_ref = _scalar_reference_fork_shield(
            hs, ht, m, quantile=q, min_drop=md, floor=fl, row_apply_mask=row_m
        )
        torch.testing.assert_close(w_vec, w_ref, rtol=1e-5, atol=1e-5)
        for k in m_ref:
            torch.testing.assert_close(m_vec[k], m_ref[k], rtol=1e-5, atol=1e-5)
    # Inactive Inf positions must never poison metrics with 0 * inf = NaN
    hs_inf = torch.tensor([[1.0, 2.0, float("inf")]])
    ht_inf = torch.tensor([[0.1, 0.2, float("inf")]])
    w_inf, m_inf = fork_shield_weights(
        hs_inf, ht_inf, torch.tensor([[1, 1, 0]]), quantile=0.5, min_drop=0.0, floor=0.0
    )
    assert torch.isfinite(w_inf).all() and all(torch.isfinite(v).all() for v in m_inf.values())


def test_invariant_15_fisher_merge_eckart_young_rslora_and_math_audit_hardening(tmp_path):
    """Property I15 (regressions for Fisher validation/rslora/modules_to_save, math_equal monomial false positives &
    scientific notation, certify_paired binary check, and short-item 5-gram contamination bypass)."""
    # 1. Exact Eckart-Young Frobenius optimality of _svd_compress_low_rank_sum vs dense full-matrix SVD
    torch.manual_seed(19)
    for _ in range(25):
        d_out, d_in = int(torch.randint(12, 28, (1,)).item()), int(torch.randint(12, 28, (1,)).item())
        b1, a1 = torch.randn(d_out, 5), torch.randn(5, d_in)
        b2, a2 = torch.randn(d_out, 5), torch.randn(5, d_in)
        dense = 0.6 * (b1.double() @ a1.double()) + 0.4 * (b2.double() @ a2.double())
        b_m, a_m, ret = _svd_compress_low_rank_sum([b1, b2], [a1, a2], [0.6, 0.4], target_rank=4)
        u, s, vh = torch.linalg.svd(dense, full_matrices=False)
        best_r4 = (u[:, :4] * s[:4]) @ vh[:4, :]
        err_ours = float((dense - b_m.double() @ a_m.double()).norm().item())
        err_opt = float((dense - best_r4).norm().item())
        assert err_ours == pytest.approx(err_opt, rel=1e-4, abs=1e-5)
        assert ret == pytest.approx(float((s[:4] ** 2).sum() / (s**2).sum()), rel=1e-6)

    # 2. Mixed use_rslora + mixed ranks + modules_to_save weighted average + strict fail-loud validations
    d_out, d_in = 12, 10
    a1, b1 = torch.randn(4, d_in), torch.randn(d_out, 4)
    a2, b2 = torch.randn(6, d_in), torch.randn(d_out, 6)
    head1, head2 = torch.ones(4, 4) * 2.0, torch.ones(4, 4) * 6.0
    p1, p2 = tmp_path / "rslora_1", tmp_path / "rslora_2"
    p1.mkdir()
    p2.mkdir()
    (p1 / "adapter_config.json").write_text(
        json.dumps({"r": 4, "lora_alpha": 8, "use_rslora": True}), encoding="utf-8"
    )
    (p2 / "adapter_config.json").write_text(
        json.dumps({"r": 6, "lora_alpha": 12, "use_rslora": False}), encoding="utf-8"
    )
    save_file(
        {"m.lora_A.weight": a1, "m.lora_B.weight": b1, "extra.weight": head1}, str(p1 / "adapter_model.safetensors")
    )
    save_file(
        {"m.lora_A.weight": a2, "m.lora_B.weight": b2, "extra.weight": head2}, str(p2 / "adapter_model.safetensors")
    )
    out_mix = tmp_path / "merged_mix"
    rep_mix = fisher_pareto_merge_lora([p1, p2], [0.75, 0.25], out_mix, target_rank=10)
    assert rep_mix["mean_svd_energy_retained"] == pytest.approx(1.0, abs=1e-8)
    assert rep_mix["used_fisher_weighting"] is False and rep_mix["n_fisher_weighted_modules"] == 0
    st_mix = load_file(str(out_mix / "adapter_model.safetensors"))
    out_scale = 8.0 / math.sqrt(10.0)
    want_dw = 0.75 * (8.0 / math.sqrt(4.0)) * (b1 @ a1) + 0.25 * (12.0 / 6.0) * (b2 @ a2)
    torch.testing.assert_close(
        out_scale * (st_mix["m.lora_B.weight"] @ st_mix["m.lora_A.weight"]), want_dw, rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(st_mix["extra.weight"], torch.ones(4, 4) * 3.0)

    # Validation refusals: partial fisher_paths, target_rank <= 0, NaN Fisher, wrong Fisher shape, bad lora_alpha
    f_good = tmp_path / "fg.safetensors"
    f_nan = tmp_path / "fnan.safetensors"
    f_badshape = tmp_path / "fbad.safetensors"
    save_file({"m.lora_B.weight": torch.ones(d_out)}, str(f_good))
    save_file({"m.lora_B.weight": torch.tensor([float("nan")] + [1.0] * (d_out - 1))}, str(f_nan))
    save_file({"m.lora_B.weight": torch.ones(d_out + 3)}, str(f_badshape))
    with pytest.raises(ValueError, match="every adapter or all None"):
        fisher_pareto_merge_lora([p1, p2], [0.5, 0.5], tmp_path / "o1", fisher_paths=[f_good, None])
    with pytest.raises(ValueError, match="target_rank"):
        fisher_pareto_merge_lora([p1, p2], [0.5, 0.5], tmp_path / "o2", target_rank=0)
    with pytest.raises(ValueError, match="Non-finite Fisher"):
        fisher_pareto_merge_lora([p1, p2], [0.5, 0.5], tmp_path / "o3", fisher_paths=[f_good, f_nan])
    with pytest.raises(ValueError, match="channel vector"):
        fisher_pareto_merge_lora([p1, p2], [0.5, 0.5], tmp_path / "o4", fisher_paths=[f_good, f_badshape])

    # 3. math_equal rejects algebraic monomial traps while keeping genuine SI units and scientific notation
    for bad_pred, gold in (
        ("2i", "2"),
        ("42x", "42"),
        ("3pi", "3"),
        ("5e", "5"),
        ("7n", "7"),
        ("2s", "2"),
        ("x = 2s", "2"),
    ):
        assert not math_equal(bad_pred, gold), f"math_equal falsely accepted {bad_pred!r} == {gold!r}"
    assert math_equal("1e-5 + x", "0.00001 + x")
    assert math_equal("x = 2 s", "2")
    assert math_equal(r"9.8\,\text{m/s^2}", "9.8")
    with pytest.raises(ValueError, match="binary 0/1"):
        certify_paired([0, 2], [0, 1])

    # 4. Short-item 5-gram containment catches paraphrased 7-word sealed items (no longer bypassed!)
    aud_short = ContaminationAuditor([("MATH-500:test", "Find the smallest prime factor of 2025.")])
    res_short = aud_short.check_text("Please find the smallest prime factor of 2025 today.", gram5_threshold=0.35)
    assert res_short["contaminated"] is True and res_short["max_gram5_containment"] == pytest.approx(1.0)


def test_invariant_16_loo_press_exact_parity_domain_stratified_and_std_free_eb():
    """Property I16: single-SVD Golub-Heath-Wahba LOO-PRESS matches brute-force N-fold ridge refitting to < 1e-10,
    domain-stratified EB completely isolates hard STEM from easy IF pass rates, and std-free EB preserves strict
    outcome dominance without 1/std variance amplification."""
    rng = np.random.default_rng(2026)
    alphas = (1e-2, 0.25, 1.0, 5.0, 25.0)
    # 1. Exact single-SVD LOO-PRESS parity vs brute-force N-fold refit across 20 random (incl. collinear) matrices
    for trial in range(20):
        n = int(rng.integers(18, 36))
        z = rng.normal(0.0, 1.0, size=(n, 4))
        if trial % 3 == 0:
            z[:, 3] = 0.98 * z[:, 0] + rng.normal(0.0, 0.05, size=n)
        true_b = rng.normal(0.0, 1.0, size=4)
        r = z @ true_b + rng.normal(0.0, 0.4, size=n)
        best_a, best_mse = select_ridge_alpha_loo_press(z, r, alphas=alphas)

        bf_best_a, bf_best_mse = alphas[0], float("inf")
        for lam in alphas:
            errs = []
            for i in range(n):
                z_m = np.delete(z, i, axis=0)
                r_m = np.delete(r, i)
                b_m = np.linalg.solve(z_m.T @ z_m + lam * np.eye(4), z_m.T @ r_m)
                errs.append(float(r[i] - z[i] @ b_m))
            mse = float(np.mean(np.square(errs)))
            if mse < bf_best_mse - 1e-15:
                bf_best_mse = mse
                bf_best_a = lam
        assert best_a == pytest.approx(bf_best_a, rel=1e-12)
        assert best_mse == pytest.approx(bf_best_mse, rel=1e-9, abs=1e-10)

    # 2. Domain-stratified EB isolation: changing easy IF pass rate MUST leave hard AIME advantages bit-identical!
    hard_aime = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    easy_if_a = [[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0]]
    easy_if_b = [[1.0, 1.0, 1.0, 1.0]] * 4
    doms = ["aime"] * 4 + ["ifeval"] * 4
    adv_a, _, _ = compute_empirical_bayes_group_advantages(
        hard_aime + easy_if_a, prior_strength=1.0, domains_by_group=doms, std_free=True
    )
    adv_b, _, _ = compute_empirical_bayes_group_advantages(
        hard_aime + easy_if_b, prior_strength=1.0, domains_by_group=doms, std_free=True
    )
    for g_a, g_b in zip(adv_a[:4], adv_b[:4], strict=True):
        assert g_a == pytest.approx(g_b, abs=1e-12)
    # Global (non-stratified) EB would have shifted hard AIME baselines when easy IF changed!
    glob_a, _, _ = compute_empirical_bayes_group_advantages(hard_aime + easy_if_a, prior_strength=1.0, std_free=True)
    glob_b, _, _ = compute_empirical_bayes_group_advantages(hard_aime + easy_if_b, prior_strength=1.0, std_free=True)
    assert glob_a[0][0] != pytest.approx(glob_b[0][0], abs=1e-4)

    # 3. Std-free EB + auto-ridge end-to-end outcome dominance + config fail-loud guards
    comps = [[f"short {g}", f"long {g} " + "w " * 50, f"bad {g} " + "z " * 120, f"bad2 {g}"] for g in range(12)]
    rews = [[1.0, 1.0, 0.0, 0.0] for _ in range(6)] + [[0.0, 0.0, 0.0, 1.0] for _ in range(6)]
    adv_sf, diag_sf = score_offline_groups(
        comps,
        rews,
        advantage_method="quantile_norm",
        best_completion_emphasis=0.0,
        confounder_debias=True,
        confounder_ridge_alpha="auto",
        confounder_outcome_dominant=True,
        james_stein_baseline=True,
        james_stein_prior_strength=1.0,
        james_stein_std_free=True,
        domains_by_group=["math"] * 6 + ["science"] * 6,
    )
    assert diag_sf.selected_ridge_alpha is not None and diag_sf.selected_ridge_alpha > 0.0
    assert diag_sf.domain_stratified_eb is True and diag_sf.std_free_eb is True
    for r_g, a_g in zip(rews, adv_sf, strict=True):
        assert all(abs(x) <= 1.5 for x in a_g)  # No 1/std explosion!
        pos_a = [a for r, a in zip(r_g, a_g, strict=True) if r == 1.0]
        neg_a = [a for r, a in zip(r_g, a_g, strict=True) if r == 0.0]
        assert min(pos_a) > max(neg_a)

    with pytest.raises(ValueError, match="confounder_debias"):
        OfflineGRPOConfig(output_dir="/tmp/t", confounder_debias=False, confounder_auto_ridge=True)
    with pytest.raises(ValueError, match="confounder_auto_ridge"):
        OfflineGRPOConfig(
            output_dir="/tmp/t", confounder_debias=True, confounder_auto_ridge=True, confounder_ridge_alpha=2.0
        )
    with pytest.raises(ValueError, match="james_stein_baseline"):
        OfflineGRPOConfig(output_dir="/tmp/t", james_stein_baseline=False, james_stein_std_free=True)


def test_invariant_17_muse_nope_stride_and_nullspace_lora_orthogonality_theorems(tmp_path):
    """Property I17: exact Muse-Glimmer 13/52 NoPE layer stride rule, hard orthogonal null-space projection
    (zero first-order interference Q^T dW_perp = 0, idempotence, Frobenius non-expansiveness), and scale-invariant
    soft Fisher curvature reduction integrated into stock-PEFT merging."""
    nope_layers = [
        i
        for i in range(52)
        if is_muse_nope_layer(f"base_model.model.language_model.layers.{i}.self_attn.q_proj.lora_A.weight")
    ]
    assert nope_layers == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]
    assert len(nope_layers) == 13

    torch.manual_seed(909)
    for _ in range(30):
        d_out, d_in, r = 20, 16, 4
        b = torch.randn(d_out, r, dtype=torch.float64)
        a = torch.randn(r, d_in, dtype=torch.float64)
        # Include rank-deficient protected basis (duplicated column) to prove SVD robustness
        q_raw = torch.randn(d_out, 3, dtype=torch.float64)
        q_def = torch.cat([q_raw, q_raw[:, :1] * 2.5], dim=1)
        b_p, a_p = project_lora_nullspace(b, a, protected_basis=q_def)
        dw = b @ a
        dw_p = b_p @ a_p
        # 1. Exact orthogonality: Q^T dW_perp == 0
        assert float((q_def.T @ dw_p).norm().item()) < 1e-11
        # 2. Exact idempotence: P(P(dW)) == P(dW)
        b_p2, a_p2 = project_lora_nullspace(b_p, a_p, protected_basis=q_def)
        torch.testing.assert_close(b_p2 @ a_p2, dw_p, rtol=1e-11, atol=1e-11)
        # 3. Frobenius non-expansiveness: ||dW_perp||_F <= ||dW||_F
        assert float(dw_p.norm().item()) <= float(dw.norm().item()) + 1e-11

    # Soft Fisher curvature damping: scale-invariant, strictly decreases Fisher curvature, leaves F=0 channels intact
    d_out, d_in, r = 16, 12, 4
    b0, a0 = torch.randn(d_out, r), torch.randn(r, d_in)
    f_prot = torch.zeros(d_out)
    f_prot[:8] = torch.rand(8) + 1.0  # Channels 0..7 protected (VLM/NoPE); channels 8..15 free (F == 0)
    b_s1, a_s1 = project_lora_nullspace(b0, a0, protected_fisher=f_prot, damping=2.0)
    b_s2, a_s2 = project_lora_nullspace(b0, a0, protected_fisher=f_prot * 1e7, damping=2.0)
    torch.testing.assert_close(b_s1 @ a_s1, b_s2 @ a_s2, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close((b_s1 @ a_s1)[8:], (b0 @ a0)[8:], rtol=1e-6, atol=1e-6)
    curv_before = float((f_prot.double() * (b0.double() @ a0.double()).pow(2).sum(dim=1)).sum().item())
    curv_after = float((f_prot.double() * (b_s1.double() @ a_s1.double()).pow(2).sum(dim=1)).sum().item())
    assert curv_after < curv_before

    # End-to-end stock-PEFT merge with protected_fisher_path + nope_layer_boost
    k_a_nope = "base_model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight"
    k_b_nope = "base_model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight"
    k_a_swa = "base_model.model.language_model.layers.2.self_attn.q_proj.lora_A.weight"
    k_b_swa = "base_model.model.language_model.layers.2.self_attn.q_proj.lora_B.weight"
    p_e = tmp_path / "e_nope"
    p_e.mkdir()
    (p_e / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": 8}), encoding="utf-8")
    save_file({k_a_nope: a0, k_b_nope: b0, k_a_swa: a0, k_b_swa: b0}, str(p_e / "adapter_model.safetensors"))
    pf_path = tmp_path / "vlm_fisher.safetensors"
    save_file({k_b_nope: f_prot, k_b_swa: f_prot}, str(pf_path))
    rep = fisher_pareto_merge_lora(
        [p_e],
        [1.0],
        tmp_path / "m_nope",
        protected_fisher_path=pf_path,
        nullspace_damping=1.5,
        nope_layer_boost=1.25,
    )
    assert rep["n_nope_boosted_modules"] == 1 and rep["n_nullspace_protected_modules"] == 2
    with pytest.raises(ValueError, match="protected_fisher_path"):
        fisher_pareto_merge_lora([p_e], [1.0], tmp_path / "m_bad", nullspace_damping=1.0)


def test_invariant_18_layer4_skeleton_firewall_and_v8_broad_corpus_verifiers():
    """Property I18: Layer-4 anti-paraphrase numeric & code-signature skeletons catch heavily reworded leaks without
    false positives; all v8 broad-corpus generators, atomic Fork-SDPO verifiers, calibration metrics, credit budget
    caps, and cluster-disjoint Train/Dev-Val isolation invariants hold strictly."""
    # 1. Layer-4 anti-paraphrase skeleton catches completely reworded math (incl. comma normalization) & renamed-arg code
    sealed = [
        ("AIME25:test", "Compute the remainder when 1,000^3 + 17*2025 + 3/4 + 144 is divided by 97."),
        ("HumanEval:test", "def has_close_elements(numbers: list[float], threshold: float) -> bool:\n    pass"),
    ]
    aud = ContaminationAuditor(sealed)
    reworded_math = "Evaluate modulo 97 the integer expression 1000^3 plus 17 times 2025 plus 3/4 plus 144."
    r_math = aud.check_text(reworded_math, gram5_threshold=0.35)
    assert r_math["contaminated"] is True and r_math["skeleton_match"] is True
    assert r_math["exact_match"] is False and r_math["span13_match"] is False

    reworded_code = "Implement:\ndef has_close_elements(arr, eps):\n    return False"
    r_code = aud.check_text(reworded_code, gram5_threshold=0.35)
    assert r_code["contaminated"] is True and r_code["skeleton_match"] is True

    # Generic prose with 2026 + trivial numbers MUST NOT trigger skeleton false positive
    num_sk, _ = extract_structural_skeletons("In 2026, complete steps 1, 2, and 3 cleanly.")
    assert num_sk is None
    assert aud.check_text("In 2026, complete steps 1, 2, and 3 cleanly.")["contaminated"] is False
    assert is_post_cutoff_date("2026-01-05") is True
    assert is_post_cutoff_date("2026-01-04") is False
    assert is_post_cutoff_date("2025-12-31") is False

    # 2. Credit budget cap ledger + visual-dependency filter
    ledger = CreditBudgetLedger(max_tavily_credits=4, max_firecrawl_credits=2)
    assert ledger.can_spend_tavily(2)
    ledger.record_tavily("q1", 3, cost=2)
    ledger.record_tavily("q2", 2, cost=2)
    assert not ledger.can_spend_tavily(2)
    ledger.record_firecrawl("https://a", cached=True, cost=1)
    assert ledger.firecrawl_used == 0 and ledger.cache_hits == 1
    assert not is_text_self_contained("As shown in the diagram below, compute the voltage across R1.")
    assert is_text_self_contained("Compute the exact thermal resistance of a 2.5 cm copper rod of area 4 cm^2.")

    # 3. v8 broad streams + atomic rich-feedback verifiers (ATEM, Formal Logic, DeepSearch, IFEval-21, Probe-SD ECE)
    atem_rows = generate_atem_tool_dag_tasks(24, seed=7)
    rec_item = atem_rows[0]
    spec0 = json.loads(rec_item["answer"])["expected_calls"][0]
    good_atem = (
        f'<atem:function_calls>\n<atem:invoke name="{spec0["name"]}">\n'
        f'<atem:parameter name="target_id">{spec0["required"]["target_id"]}</atem:parameter>\n'
        f'<atem:parameter name="limit">{spec0["required"]["limit"]}</atem:parameter>\n'
        f'<atem:parameter name="confirm">true</atem:parameter>\n'
        f"</atem:invoke>\n</atem:function_calls>"
    )
    assert verify_v8_completion(rec_item, "", good_atem) == (1.0, "OK")
    r_bad, diag_bad = verify_v8_completion(rec_item, "", good_atem.replace("<atem:function_calls>", ""))
    assert r_bad == 0.0 and "ToolError" in diag_bad
    r_leak, diag_leak = verify_v8_completion(rec_item, "", good_atem + " \\boxed{1}")
    assert r_leak == 0.0 and "LeakError" in diag_leak

    logic_rows = generate_formal_logic_sat_tasks(20, seed=9)
    assert len(logic_rows) == 20
    assert verify_v8_completion(logic_rows[0], "", f"Therefore \\boxed{{{logic_rows[0]['answer']}}}.") == (1.0, "OK")
    assert verify_v8_completion(logic_rows[0], "", "No box here")[0] == 0.0

    ds_rows = generate_deepsearch_grounding_tasks([], 24, seed=11)
    unans = ds_rows[0]  # i % 4 == 0 -> unanswerable
    ans_row = ds_rows[1]
    ans_spec = json.loads(ans_row["answer"])
    assert verify_v8_completion(unans, "", "Insufficient evidence in the provided documents.") == (1.0, "OK")
    assert verify_v8_completion(unans, "", "The deficit was 42 MW [doc_1].")[0] == 0.0
    good_ds = f"Recorded output was {ans_spec['required_facts'][0]} [{ans_spec['required_docs'][0]}]."
    assert verify_v8_completion(ans_row, "", good_ds) == (1.0, "OK")
    assert verify_v8_completion(ans_row, "", good_ds + " [doc_99]")[0] == 0.0  # Hallucinated citation rejected!

    if_rows = generate_full_ifeval_21_tasks(28, seed=13)
    if_json_row = [r for r in if_rows if "json_format" in r["answer"]][0]
    assert verify_v8_completion(if_json_row, "", '{"risk": "quench", "mitigation": "dump heater"}') == (1.0, "OK")
    r_if_leak, d_if_leak = verify_v8_completion(if_json_row, "", '{"risk": "x", "mitigation": "y"} \\boxed{1}')
    assert r_if_leak == 0.0 and "LeakError" in d_if_leak

    # Probe-SD calibration metrics exactness
    cal_perf = compute_calibration_metrics([0.0, 0.0, 1.0, 1.0], [0, 0, 1, 1])
    assert cal_perf["ece"] == pytest.approx(0.0) and cal_perf["brier"] == pytest.approx(0.0)
    cal_over = compute_calibration_metrics([0.95, 0.95, 0.95, 0.95], [1, 0, 0, 0])
    assert cal_over["ece"] == pytest.approx(0.70, abs=1e-6)
    with pytest.raises(ValueError, match="probabilities"):
        compute_calibration_metrics([1.2], [1])

    # Cluster-disjoint Train / Dev-Val isolation across all streams combined
    combined = atem_rows + logic_rows + ds_rows + if_rows
    tr, dv = split_disjoint_train_dev_val(combined, dev_val_fraction=0.20, seed=2026)
    iso = verify_split_isolation(tr, dv)
    assert iso["isolated"] is True and iso["shared_exact_hashes"] == 0 and not iso["shared_split_groups"]
    assert iso["skeleton_leaks"] == 0 and len(tr) > 0 and len(dv) > 0


def test_invariant_19_openrouter_budget_compiler_and_whitecircle_policy_gate_theorems():
    """Property I19: OpenRouter budget ledger enforces hard USD cap & zero-cost cache hits, atomic SDPO hint
    sanitizer strips CoT/code-fences and bounds word count, compiled verifier validator rejects unverified/leaked
    items, and White Circle policy gating never promotes failing rollouts while monotonically attenuating flagged
    passes and validating Halo's exact checklist schema."""
    # 1. OpenRouter hard USD cap + disk cache zero-cost accounting
    ledger = OpenRouterBudgetLedger(max_usd=0.05)
    assert ledger.can_spend(0.03)
    ledger.record(task="compile", model="m", cost_usd=0.03, prompt_tokens=100, completion_tokens=50, cached=False)
    ledger.record(task="compile", model="m", cost_usd=0.99, cached=True)  # Cache hit MUST charge 0.00!
    assert ledger.spent_usd == pytest.approx(0.03) and ledger.cache_hits == 1
    assert not ledger.can_spend(0.03)
    with pytest.raises(ValueError, match="max_usd"):
        OpenRouterBudgetLedger(max_usd=-1.0)

    # 2. Atomic Fork-SDPO hint sanitizer strips <think> blocks and code blocks and strictly bounds words
    messy = "<think>Long hidden CoT reasoning that must never leak.</think> ```python\nx=1\n``` " + " ".join(
        f"w{i}" for i in range(80)
    )
    clean_hint = sanitize_atomic_sdpo_hint(messy, max_words=24)
    assert "<think>" not in clean_hint and "```" not in clean_hint and len(clean_hint.split()) <= 24

    # 3. Compiled verifier validator executes code self-check & enforces 4-layer contamination firewall
    aud = ContaminationAuditor([("HumanEval:test", "def has_close_elements(numbers: list[float], threshold: float):")])
    ok_code, _ = validate_compiled_verifier_item(
        {
            "problem": "Write a pure Python function returning the greatest common divisor of two positive integers.",
            "verifier": "python_exec",
            "reference_code": "def my_gcd(a, b):\n    while b: a, b = b, a % b\n    return a",
            "tests": ["assert my_gcd(12, 18) == 6", "assert my_gcd(7, 13) == 1"],
        },
        auditor=aud,
    )
    assert ok_code is True
    bad_code, reason_bad = validate_compiled_verifier_item(
        {
            "problem": "Write a pure Python function returning the greatest common divisor of two positive integers.",
            "verifier": "python_exec",
            "reference_code": "def my_gcd(a, b): return 999",
            "tests": ["assert my_gcd(12, 18) == 6", "assert my_gcd(7, 13) == 1"],
        },
        auditor=aud,
    )
    assert bad_code is False and "failed its own unit tests" in reason_bad
    leaked_code, reason_leak = validate_compiled_verifier_item(
        {
            "problem": "Implement def has_close_elements(arr, eps) returning True if any pair is closer than eps.",
            "verifier": "python_exec",
            "reference_code": "def has_close_elements(arr, eps): return False",
            "tests": ["assert not has_close_elements([], 1.0)", "assert not has_close_elements([1.0], 0.5)"],
        },
        auditor=aud,
    )
    assert leaked_code is False and "contaminated" in reason_leak

    # 4. White Circle Muse-Glimmer policy JSON matches Halo schema & policy gate satisfies monotonicity/non-promotion
    pol_path = Path(__file__).resolve().parents[3] / "scripts/ft_meta/whitecircle_muse_policies.json"
    pol_summary = validate_whitecircle_policy_file(pol_path)
    assert pol_summary["total_policies"] == 7 and pol_summary["sets"]["epistemic_integrity"] == 5

    rng = np.random.default_rng(515)
    for _ in range(100):
        ps1, ps2 = sorted(rng.uniform(0.0, 1.0, size=2).tolist())
        # Failing task rollout MUST ALWAYS remain 0.0 regardless of policy cleanliness!
        r_fail, _ = apply_policy_gate_with_diagnostic(0.0, ps2, [])
        assert r_fail == 0.0
        # Passing rollout is monotonically non-decreasing in policy_score and bounded in [0, 1]
        r1, d1 = apply_policy_gate_with_diagnostic(1.0, ps1, ["Fabricated citation"])
        r2, _ = apply_policy_gate_with_diagnostic(1.0, ps2, [])
        assert 0.0 <= r1 <= r2 <= 1.0
        assert "PolicyError" in d1
    r_strict, d_strict = apply_policy_gate_with_diagnostic(1.0, 0.8, ["Spurious format"], strict_gate=True)
    assert r_strict == 0.0 and "Spurious format" in d_strict
    assert apply_policy_gate_with_diagnostic(1.0, 1.0, []) == (1.0, "OK")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
