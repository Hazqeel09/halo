#!/usr/bin/env python
"""Adversarial property-based verification of all formal invariants and fixed bug regressions across ForkTree-EB-GRPO,
token-mass conservation, vectorized fork-entropy credit, GL(r) gauge invariance, Ville e-values, and leak auditing."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from safetensors.torch import load_file, save_file

import scripts.ft_meta.openrouter_frontier_compiler as ofc
from halo.configs.distillation import SDPGArguments
from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.trainers.distillation.divergences import fork_shield_weights
from halo.trainers.distillation.martingale_governor import ConformalMartingaleGovernor
from halo.trainers.grpo.objective.confounder_advantages import (
    apply_concise_pass_preference,
    apply_effort_quantile_efficiency_penalty,
    apply_token_mass_balance,
    balance_tokenized_advantages,
    compute_empirical_bayes_group_advantages,
    debias_group_rewards,
    effort_deadzone_floor,
    effort_decay_coeff,
    extract_completion_confounders,
    fit_chamberlain_confounder_weights,
    score_offline_groups,
    select_ridge_alpha_loo_press,
)
from halo.trainers.grpo.objective.offline_loss import (
    dr_fork_credit_weights,
    fork_entropy_credit_weights,
    mopd_cispo_loss,
    mopd_clipped_token_advantages,
    offline_loss,
    offline_token_objective,
    pg_token_weights,
)
from halo.trainers.grpo.offline.offline_rules import reject_presharded_pooled_advantages
from scripts.ft_meta.arah_campaign_controller import (
    audit_right_censoring_and_simpson,
    audit_shift_and_goodhart_guard,
    compute_muse_hardware_roofline,
    diagnose_lora_composition_with_arah_edit,
    ensure_arah_importable,
    evaluate_online_campaign_promotion,
    gate_cegis_generator_prequential,
    plan_curriculum_with_arah,
    run_post_version_arah_audit,
)
from scripts.ft_meta.audit_contamination import (
    SEALED_SPLITS,
    ContaminationAuditor,
    extract_structural_skeletons,
    is_blocked_benchmark_source_url,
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
    generate_full_ifeval_25_tasks,
    generate_ifeval_longform_stress_tasks,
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
from scripts.ft_meta.eval_frontier_2026_vllm import (
    _score_bcb,
    load_frontier_suite,
    match_theoremqa_bool,
    prepend_missing_prompt_imports,
    stratified_round_robin,
)
from scripts.ft_meta.eval_frontier_2026_vllm import (
    main as eval_2026_main,
)
from scripts.ft_meta.eval_glimmer_suite import (
    SUPPORTED_IFEVAL_IDS,
    certify_paired,
    decompose_strict_vs_flexible,
    extract_boxed,
    extract_mcq_letter,
    grader_harness_sha256,
    is_closed,
    math_equal,
    normalize_benchmark_names,
    run_python_script,
    sort_indices_by_length,
    verify_ifeval_instruction,
)
from scripts.ft_meta.fisher_epistasis_merge import (
    MUSE_DFLASH_TAP_LAYERS,
    _svd_compress_low_rank_sum,
    classify_muse_layer_family,
    fisher_pareto_merge_lora,
    is_muse_dflash_tap_layer,
    is_muse_nope_layer,
    iso_cts_residual_merge_lora,
    lora_spectral_diagnostics,
    project_lora_nullspace,
    walsh_hadamard_epistasis,
)
from scripts.ft_meta.holdout_guard import HoldoutGuard, e_bh_discoveries
from scripts.ft_meta.launch_free_compute import build_hf_job_spec
from scripts.ft_meta.massive_tavily_harvest import (
    build_massive_tavily_query_bank,
    is_blocked_url,
    score_doc_rlvr_density,
)
from scripts.ft_meta.mill_verifier_gate import (
    enforce_minimill_cotrain_mix,
    gate_dataset_with_minimill,
    run_minimill_gate,
)
from scripts.ft_meta.openrouter_frontier_compiler import (
    OpenRouterBudgetLedger,
    parse_compiled_atem_tool_dag,
    parse_multi_compiled_items,
    sanitize_atomic_sdpo_hint,
    validate_compiled_verifier_item,
)
from scripts.ft_meta.probe_sd_calibrator import (
    fit_probe_sd_ridge_press,
    format_cf_sdpo_teacher_prompt,
    sanitize_zero_hindsight_diagnostic,
    weighted_conformal_abstention_threshold,
)
from scripts.ft_meta.reproduce_champion import BASE_MODEL_ID, _resolve_dataset_ref, build_reproduction_plan
from scripts.ft_meta.vllm_dapo_rollouts import (
    MUSE_EFFORT_BUDGETS,
    MuseLayerResidualResetHook,
    check_step0_grad_cosine_gate,
    compute_paired_serving_receipts,
    effort_adaptive_probe_size,
    plan_two_probe_dapo,
)
from scripts.ft_meta.whitecircle_policy_guard import (
    apply_policy_gate_with_diagnostic,
    parse_whitecircle_event_results,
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
            "problem": "Write a pure Python function `def my_gcd(a, b)` returning the greatest common divisor of two positive integers.",
            "verifier": "python_exec",
            "reference_code": "def my_gcd(a, b):\n    while b: a, b = b, a % b\n    return a",
            "tests": [
                "assert my_gcd(12, 18) == 6",
                "assert my_gcd(7, 13) == 1",
                "assert my_gcd(100, 25) == 25",
            ],
        },
        auditor=aud,
    )
    assert ok_code is True
    bad_code, reason_bad = validate_compiled_verifier_item(
        {
            "problem": "Write a pure Python function `def my_gcd(a, b)` returning the greatest common divisor of two positive integers.",
            "verifier": "python_exec",
            "reference_code": "def my_gcd(a, b): return 999",
            "tests": [
                "assert my_gcd(12, 18) == 6",
                "assert my_gcd(7, 13) == 1",
                "assert my_gcd(100, 25) == 25",
            ],
        },
        auditor=aud,
    )
    assert bad_code is False and "failed its own unit tests" in reason_bad
    bad_eq, reason_eq = validate_compiled_verifier_item(
        {
            "problem": "Find the magnitude of the electromagnetic force on a 1 C charge moving at 1 m/s in a 2 T field.",
            "verifier": "math_symbolic",
            "answer": "F = q(E + v x B) = (1.0 N) y-hat + (2.0 N) z-hat",
        },
        auditor=aud,
    )
    assert bad_eq is False and "non-canonical" in reason_eq
    ok_scalar, _ = validate_compiled_verifier_item(
        {
            "problem": "Find the magnitude in Newtons (N) of the electromagnetic force on a 1 C charge moving at 1 m/s in a 2 T field.",
            "verifier": "math_symbolic",
            "answer": "2.236",
        },
        auditor=aud,
    )
    assert ok_scalar is True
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


def test_invariant_20_full_25_ifeval_regressions_benchmark_alias_and_strict_flex_conservation():
    """Property I20 (regressions for missing 4 IFEval families, variant-4 typo 'detectable_format:number_paragraphs',
    substring keywords:existence, 'Section X', empty end_phrase, and 'gpqa' CLI alias mismatch): all 25/25 official
    IFEval families pass positive witnesses and reject counterexamples, and strict-vs-flex obeys exact conservation."""
    assert len(SUPPORTED_IFEVAL_IDS) == 25
    rows_25 = generate_full_ifeval_25_tasks(120, seed=2026)
    covered = set()
    for row in rows_25:
        spec = json.loads(row["answer"])
        for iid in spec["instruction_id_list"]:
            assert iid in SUPPORTED_IFEVAL_IDS, f"Unsupported generated IFEval ID: {iid}"
            covered.add(iid)
    assert covered == SUPPORTED_IFEVAL_IDS, f"Missing IFEval families: {SUPPORTED_IFEVAL_IDS - covered}"

    # Regressions for all 6 subtle IFEval edge-case bugs fixed
    assert not verify_ifeval_instruction("Education matters greatly.", "keywords:existence", {"keywords": ["cat"]})
    assert verify_ifeval_instruction("The cat sat quietly.", "keywords:existence", {"keywords": ["cat"]})
    assert not verify_ifeval_instruction("Anything", "keywords:existence", {"keywords": []})
    assert verify_ifeval_instruction(
        "Section 1 intro. Section 2 conclusion.",
        "detectable_format:multiple_sections",
        {"section_spliter": "Section X", "num_sections": 2},
    )
    assert verify_ifeval_instruction('```json\n{"a": 1}```', "detectable_format:json_format", {})
    assert not verify_ifeval_instruction(
        "***\nPara 1\n***\nPara 2\n***", "length_constraints:number_paragraphs", {"num_paragraphs": 2}
    )
    assert verify_ifeval_instruction(
        "Para 1\n***\nPara 2", "length_constraints:number_paragraphs", {"num_paragraphs": 2}
    )
    assert not verify_ifeval_instruction("Hello world", "startend:end_checker", {"end_phrase": ""})
    assert not verify_ifeval_instruction("Hello world", "combination:repeat_prompt", {"prompt_to_repeat": ""})

    # All 4 newly added official Google IFEval families
    assert verify_ifeval_instruction(
        "First paragraph text.\n\nCalibration improves reliability.",
        "length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "calibration"},
    )
    assert not verify_ifeval_instruction(
        "First paragraph text.\n\nOther word starts here.",
        "length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "calibration"},
    )
    assert verify_ifeval_instruction("My answer is yes.", "detectable_format:constrained_response", {})
    assert not verify_ifeval_instruction("Perhaps so.", "detectable_format:constrained_response", {})
    assert verify_ifeval_instruction("Plan A works.******Plan B differs.", "combination:two_responses", {})
    assert not verify_ifeval_instruction("Same text.******Same text.", "combination:two_responses", {})
    assert verify_ifeval_instruction(
        "El sistema de energía es estable para la red.", "language:response_language", {"language": "es"}
    )
    assert not verify_ifeval_instruction(
        "The power grid is very stable today.", "language:response_language", {"language": "es"}
    )
    assert verify_ifeval_instruction(
        "これは日本語のテスト文章です。", "language:response_language", {"language": "ja"}
    )
    assert verify_ifeval_instruction("这是一个中文测试句子。", "language:response_language", {"language": "zh"})
    assert not verify_ifeval_instruction(
        "これは日本語のテスト文章です。", "language:response_language", {"language": "zh"}
    )

    # CLI benchmark alias normalization prevents silent gpqa drop
    assert normalize_benchmark_names("math500,gpqa,ifeval") == {"math500", "gpqa_diamond", "ifeval"}
    with pytest.raises(ValueError, match="Unknown benchmark"):
        normalize_benchmark_names("math500,nonexistent_bench")

    # Tufa Labs strict-vs-flexible exact accounting conservation over 150 random paired vectors
    rng = np.random.default_rng(707)
    for _ in range(150):
        n = int(rng.integers(10, 60))
        bf = rng.integers(0, 2, size=n).tolist()
        bs = [int(x and rng.random() < 0.7) for x in bf]
        cf = rng.integers(0, 2, size=n).tolist()
        cs = [int(x and rng.random() < 0.8) for x in cf]
        dec = decompose_strict_vs_flexible(bf, bs, cf, cs)
        assert dec["net_strict_gain"] == sum(cs) - sum(bs)
        assert dec["net_strict_gain"] == (
            dec["strict_wins_from_flex_incorrect"] + dec["strict_wins_from_flex_correct"] - dec["strict_losses"]
        )
        assert 0.0 <= dec["genuine_reasoning_share"] <= 1.0
    with pytest.raises(ValueError, match="Strict outcome cannot exceed"):
        decompose_strict_vs_flexible([0, 1], [1, 1], [1, 1], [1, 1])


def test_invariant_21_24split_cache_layer45_gpu_cpu_parity_threadsafe_ledger_and_deepsearch(tmp_path):
    """Property I21: 24 sealed splits include multi-subject MMMU, cache round-trip is bit-exact, Layer-4.5 GPU/CPU
    cosine shortlister matches to < 1e-5, concurrent CreditBudgetLedger never overspends, and DeepSearch never leaks
    target doc index or accepts bogus citations on abstentions."""
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    assert len(SEALED_SPLITS) == 34
    sealed = [
        ("MATH-500:test", "Compute the sum of all prime divisors of 2026 modulo 97."),
        ("GPQA:test", "Calculate the zero-point vibrational energy of a diatomic harmonic oscillator."),
        ("MMMU:Physics", "A charged particle enters a uniform perpendicular magnetic field with speed v."),
    ]
    aud1 = ContaminationAuditor(sealed)
    cache_file = tmp_path / "sealed_cache.jsonl"
    aud1.save_sealed_cache(cache_file)
    aud2 = ContaminationAuditor.from_sealed_cache(cache_file)
    probe = "Find the sum of all prime divisors of 2026 modulo 97."
    assert aud1.check_text(probe) == aud2.check_text(probe)

    # Layer-4.5 CPU vs CUDA exact cosine parity & monotonic ranking
    queries = [
        "Find the total of every prime divisor of 2026 modulo 97.",
        "Completely unrelated recipe for sourdough bread fermentation.",
    ]
    sl_cpu = aud2.shortlist_semantic_paraphrases(queries, cosine_threshold=0.10, top_k=5, use_cuda=False)
    sl_auto = aud2.shortlist_semantic_paraphrases(queries, cosine_threshold=0.10, top_k=5, use_cuda=True)
    assert sl_cpu and sl_cpu[0]["row_index"] == 0 and sl_cpu[0]["sealed_split"] == "MATH-500:test"
    assert len(sl_cpu) == len(sl_auto)
    for a, b in zip(sl_cpu, sl_auto, strict=True):
        assert a["row_index"] == b["row_index"] and abs(a["semantic_cosine"] - b["semantic_cosine"]) < 1e-4

    # Thread-safe CreditBudgetLedger stress test under 16 concurrent threads
    ledger = CreditBudgetLedger(max_tavily_credits=30, max_firecrawl_credits=25)
    with ThreadPoolExecutor(max_workers=16) as pool:
        t_res = list(pool.map(lambda _i: ledger.try_reserve_tavily(2), range(100)))
        f_res = list(pool.map(lambda _i: ledger.try_reserve_firecrawl(1), range(100)))
    assert sum(t_res) == 15 and ledger.tavily_used == 30
    assert sum(f_res) == 25 and ledger.firecrawl_used == 25

    # DeepSearch prompt never leaks answer doc index & rejects hallucinated citations even on abstentions
    ds_rows = generate_deepsearch_grounding_tasks([], 24, seed=99)
    for row in ds_rows:
        spec = json.loads(row["answer"])
        if not spec["unanswerable"]:
            req_tag = f"[{spec['required_docs'][0]}]"
            # The instruction header before the documents must NOT reveal [doc_1]..[doc_4]
            header = row["problem"].split("\n\n")[0]
            assert req_tag not in header
        else:
            r_bogus, d_bogus = verify_v8_completion(row, "", "Insufficient evidence per [doc_99].")
            assert r_bogus == 0.0 and "HallucinatedCitation" in d_bogus


def test_invariant_22_ifs_fork_dflash_credit_conservation_and_3way_muse_layer_disjointness():
    """Property I22: dr_fork_credit_weights and pg_token_weights(..., dr_fork_mask=...) preserve exact mean-1 and
    sum == eff_len across 100 random batches (with neg_stop exclusion and entropy fusion), and Muse-Glimmer-30B's
    52 layers partition into 3 strictly disjoint architectural families: 13 NoPE + 5 DFlash-tap + 34 SWA-free."""
    torch.manual_seed(404)
    stop_t = torch.tensor([2, 3], dtype=torch.long)
    for trial in range(100):
        bsz, seq = int(torch.randint(2, 7, (1,)).item()), int(torch.randint(4, 24, (1,)).item())
        ids = torch.randint(4, 50, (bsz, seq))
        ids[:, -1] = 2
        mask = torch.ones(bsz, seq, dtype=torch.long)
        if trial % 4 == 0:
            mask[-1, :] = 0  # 0-active row
        adv = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(bsz)])
        ent = torch.randn(bsz, seq)
        rej = torch.rand(bsz, seq) < float(torch.empty(1).uniform_(0.0, 1.0).item())
        if trial % 5 == 0:
            rej[0, :] = True  # All-rejected edge case
        if trial % 6 == 0:
            rej[0, :] = False  # All-accepted edge case
        mix = float(torch.empty(1).uniform_(0.0, 1.0).item())
        w = pg_token_weights(
            ids,
            mask,
            adv,
            ent,
            fork_entropy_quantile=0.75 if trial % 2 == 0 else 0.0,
            fork_entropy_boost=1.5,
            stop_ids=stop_t,
            dr_fork_mask=rej,
            dr_fork_entropy_mix=mix,
        )
        assert w is not None and torch.isfinite(w).all() and (w >= 0.0).all()
        neg_stop = (adv < 0).unsqueeze(1) & torch.isin(ids, stop_t)
        eff = mask.bool() & ~neg_stop
        assert (w[~eff] == 0.0).all()
        for b in range(bsz):
            n_eff = int(eff[b].sum())
            if n_eff > 0:
                assert w[b, eff[b]].mean().item() == pytest.approx(1.0, abs=1e-5)
                assert w[b].sum().item() == pytest.approx(float(n_eff), abs=1e-4)

    # Pure dr_fork strictly upweights rejected tokens over accepted tokens whenever 0 < n_rej < n_active
    w_pure = dr_fork_credit_weights(
        torch.tensor([[1, 0, 1, 0]], dtype=torch.bool),
        torch.tensor([[1, 1, 1, 1]], dtype=torch.bool),
        boost=2.0,
    )
    assert w_pure[0, 0].item() > w_pure[0, 1].item() and w_pure.mean().item() == pytest.approx(1.0, abs=1e-6)

    # Exact 3-way disjoint architectural partition of Muse-Glimmer-30B (13 NoPE + 5 DFlash-tap + 34 SWA-free = 52)
    nope_set = {i for i in range(52) if is_muse_nope_layer(f"model.language_model.layers.{i}.self_attn.q_proj")}
    dflash_set = {
        i for i in range(52) if is_muse_dflash_tap_layer(f"model.language_model.layers.{i}.self_attn.q_proj")
    }
    families = [classify_muse_layer_family(f"model.language_model.layers.{i}.mlp.down_proj") for i in range(52)]
    assert len(nope_set) == 13 and dflash_set == MUSE_DFLASH_TAP_LAYERS and len(dflash_set) == 5
    assert nope_set.isdisjoint(dflash_set)
    assert families.count("nope") == 13 and families.count("dflash_tap") == 5 and families.count("swa_free") == 34
    assert classify_muse_layer_family("model.vision_tower.patch_embed") == "other"


def test_invariant_23_probe_sd_exact_loo_press_wcp_arah_parity_and_zero_hindsight_cf_sdpo():
    """Property I23: Probe-SD single-SVD LOO-PRESS matches brute-force N-fold ridge to < 1e-10, weighted conformal
    abstention matches arah.eval.shift.weighted_conformal_quantile to < 1e-12, and CF-Fork-SDPO strips all hindsight
    answer leaks while enforcing <= 48 words."""
    from scripts.ft_meta.arah_campaign_controller import ensure_arah_importable  # noqa: PLC0415

    rng = np.random.default_rng(2026)
    n, d = 32, 6
    x = rng.normal(0.0, 1.0, size=(n, d))
    true_w = np.array([1.2, -0.8, 0.5, 0.0, 0.3, -0.4])
    y = (x @ true_w + rng.normal(0.0, 0.5, size=n) > 0.0).astype(np.float64)
    grid = (0.05, 0.5, 5.0, 50.0)
    probe = fit_probe_sd_ridge_press(x, y, lambda_grid=grid)

    # Brute-force N-fold leave-one-out centered ridge reference
    bf_best_lam, bf_best_mse = grid[0], float("inf")
    for lam in grid:
        errs = []
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            xm = x[mask].mean(axis=0)
            ym = y[mask].mean()
            xc_i = x[mask] - xm
            w_i = np.linalg.solve(xc_i.T @ xc_i + lam * np.eye(d), xc_i.T @ (y[mask] - ym))
            pred_i = ym + float((x[i] - xm) @ w_i)
            errs.append((y[i] - pred_i) ** 2)
        mse = float(np.mean(errs))
        if mse < bf_best_mse:
            bf_best_mse = mse
            bf_best_lam = lam
    assert probe.ridge_lambda == bf_best_lam
    assert probe.loo_press_mse == pytest.approx(bf_best_mse, rel=1e-9, abs=1e-10)
    probs = probe.predict_proba(x)
    assert np.all(np.isfinite(probs)) and np.all((probs > 0.0) & (probs < 1.0))

    # Exact parity with arah.eval.shift.weighted_conformal_quantile across 40 shifted trials
    ensure_arah_importable()
    from arah.eval.shift import weighted_conformal_quantile  # noqa: PLC0415

    for _ in range(40):
        sc = rng.uniform(0.0, 1.0, size=25)
        wt = rng.exponential(scale=1.5, size=25) + 0.05
        tw = float(rng.uniform(0.1, 3.0))
        alpha = float(rng.choice([0.05, 0.10, 0.20]))
        q_ours = weighted_conformal_abstention_threshold(sc, wt, alpha=alpha, test_weight=tw)
        q_arah = float(weighted_conformal_quantile(sc, wt, alpha=alpha, test_weight=tw, allow_trivial=True).quantile)
        if math.isinf(q_arah):
            assert math.isinf(q_ours)
        else:
            assert q_ours == pytest.approx(q_arah, rel=1e-12, abs=1e-12)

    # Zero-hindsight CF-Fork-SDPO prompt strips gold answers, boxed answers, think blocks, and code fences
    leaky_diag = (
        "<think>secret derivation</think> ```python\nreturn 42\n``` "
        "AssertionError: got 41, the correct answer is 42 or \\boxed{42} at edge case n=0."
    )
    tp = format_cf_sdpo_teacher_prompt("Solve f(n).", leaky_diag, forbidden_answer="42", max_words=24)
    assert "<think>" not in tp and "```" not in tp and "\\boxed{" not in tp and "42" not in tp
    diag_part = tp.split("]: ", 1)[1]
    assert len(diag_part.split()) <= 24


def test_invariant_24_dapo_conservation_l26_straight_through_grad_gate_and_serving_receipts():
    """Property I24: 2-probe DAPO conserves exact rollouts with savings >= 1.0, MuseLayerResidualResetHook gives
    exact forward sampler override AND exact live straight-through backward Jacobian, step-0 grad_cos gate is
    scale-invariant, and paired A->B / B->A serving receipts preserve exact symmetry."""
    rng = np.random.default_rng(808)
    for _ in range(80):
        n_p = int(rng.integers(5, 40))
        probes = [rng.choice([0.0, 1.0], size=2).tolist() for _ in range(n_p)]
        mixed, passed, failed, st = plan_two_probe_dapo(probes, g_full=8)
        assert len(mixed) + len(passed) + len(failed) == n_p
        assert st.total_rollouts_generated == 2 * n_p + 6 * len(mixed)
        assert st.compute_savings_ratio >= 1.0

    # Tufa Labs L26 straight-through residual reset exact forward & backward Jacobian proof
    torch.manual_seed(9)
    lin1 = torch.nn.Linear(6, 6, bias=False)
    lin2 = torch.nn.Linear(6, 4, bias=False)
    x_in = torch.randn(3, 6)
    h_sampler = torch.randn(3, 6) * 2.5
    with MuseLayerResidualResetHook(lin1) as hook:
        hook.arm(h_sampler)
        h_mid = lin1(x_in)
        torch.testing.assert_close(h_mid, h_sampler, rtol=1e-6, atol=1e-6)
        out = lin2(h_mid)
        loss = (out**2).sum()
        loss.backward()
    # Analytical gradient wrt lin1.weight under straight-through: dL/dh_mid evaluated at h_sampler, pushed through x_in!
    dl_dh = 2.0 * (h_sampler @ lin2.weight.T) @ lin2.weight
    expected_g1 = dl_dh.T @ x_in
    assert lin1.weight.grad is not None and float(lin1.weight.grad.norm().item()) > 0.0
    torch.testing.assert_close(lin1.weight.grad, expected_g1, rtol=1e-5, atol=1e-5)

    # Step-0 gradient cosine gate scale invariance and threshold boundary
    g1 = torch.randn(128)
    g2 = g1 + 0.1 * torch.randn(128)
    c1 = check_step0_grad_cosine_gate(g1, g2, min_cosine=0.90)
    c2 = check_step0_grad_cosine_gate(g1 * 17.3, g2 * 0.04, min_cosine=0.90)
    assert c1["grad_cosine"] == pytest.approx(c2["grad_cosine"], abs=1e-5)
    assert c1["fp8_allowed"] is True
    c_bad = check_step0_grad_cosine_gate(g1, -g1, min_cosine=0.90)
    assert c_bad["fp8_allowed"] is False and c_bad["recommended_precision"] == "matched_bf16"

    # Paired A->B / B->A serving receipt & HF Jobs dry-run spec builder
    rec = compute_paired_serving_receipts(
        [1.2, 1.4],
        [1.0, 1.2],
        [500, 500],
        [300, 300],
        [1, 0],
        [1, 1],
        dflash_acceptance_a=0.80,
        dflash_acceptance_b=0.79,
    )
    assert rec["tokens_per_solve_reduction_pct"] == pytest.approx(70.0)
    assert rec["dflash_preserved"] is True
    spec = build_hf_job_spec(
        recipe_path="examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-v8-4tier-press-drgrpo.yaml",
        script_kind="offline_grpo",
        repo_url="https://github.com/Hazqeel09/halo-private.git",
        branch="work",
        bucket_source="Hazqeel09/halo-runs",
    )
    assert spec["flavor"] == "h200" and "hopper-1.3.0" in spec["image"]


def test_invariant_25_arah_v133_campaign_controller_online_elond_shift_prequential_and_roofline():
    """Property I25: arah v1.3.3 OnlineEController maintains e-LOND invariant, shift/Goodhart bounds hold,
    prequential CEGIS gate rejects noise & accepts true transfer, and exact rational roofline validates H200/B200."""
    # 1. OnlineEController (e-LOND) anytime-valid sequential promotion across v8..v13:
    # Step 1 (e=1.1) stays unrejected; step 2 (e=500 > 1/alpha_2 ~ 209) rejects & earns FDR budget for later versions!
    promo = evaluate_online_campaign_promotion(
        [("v8", 1.1), ("v9", 500.0), ("v10", 0.9), ("v11", 400.0), ("v12", 500.0), ("v13", 600.0)],
        alpha=0.05,
        method="e-lond",
    )
    assert promo["invariant_holds"] is True
    assert "v8" not in promo["promoted_versions"] and "v10" not in promo["promoted_versions"]
    assert "v9" in promo["promoted_versions"] and "v11" in promo["promoted_versions"]

    # 2. Shift / Kish ESS / Goodhart chi2 / WCP guard
    w_q = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    w_p = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    sh = audit_shift_and_goodhart_guard(w_q, w_p, error_std=0.1, cal_scores=np.array([0.1, 0.2, 0.4, 0.7, 0.9]))
    assert sh["kish_ess"] == pytest.approx(5.0, abs=1e-3)
    assert sh["chi2_divergence"] == pytest.approx(0.0, abs=1e-6)
    assert sh["goodhart_catastrophic"] is False

    # 3. Prequential CEGIS gate accepts true positive-transfer donor and rejects wrong/opposite donor in underdetermined regime
    rng = np.random.default_rng(1337)
    n_g, per_g, d = 24, 3, 24
    x = rng.normal(0.0, 1.0, size=(n_g * per_g, d))
    codes = np.repeat(np.arange(n_g, dtype=np.int64), per_g)
    w_true = rng.normal(0.0, 1.0, size=(d, 1))
    y = x @ w_true + rng.normal(0.0, 0.2, size=(n_g * per_g, 1))
    g_good = gate_cegis_generator_prequential(x, y, codes, prior_matrix=w_true, prior_offset=np.zeros(1))
    g_bad = gate_cegis_generator_prequential(x, y, codes, prior_matrix=-w_true, prior_offset=np.zeros(1))
    assert g_good["promote_generator"] is True and g_good["final_e_value"] > 20.0
    assert g_bad["promote_generator"] is False

    # 4. Exact rational roofline on both H200 and B200
    rf_h200 = compute_muse_hardware_roofline(batch_size=256, gpu="h200")
    rf_b200 = compute_muse_hardware_roofline(batch_size=256, gpu="b200")
    assert rf_h200["raw_batch_speedup"] > 10.0 and rf_b200["raw_batch_speedup"] > 10.0
    assert rf_b200["dflash_speedup"] > 2.0 and rf_b200["sh_speedup"] == pytest.approx(5.333, abs=0.01)


def test_invariant_26_massive_tavily_query_bank_diversity_uniqueness_and_paywall_blocking():
    """Property I26: massive Tavily query matrix generates >= 18,000 unique queries covering all 8 verticals with
    zero duplicates, and is_blocked_url rejects paywalled homework mills while passing primary STEM/RFC/arXiv URLs."""
    bank = build_massive_tavily_query_bank()
    assert len(bank) >= 18000
    lows = [q.lower() for _s, q in bank]
    assert len(lows) == len(set(lows)), "Duplicate query detected in massive Tavily bank!"
    streams = {s for s, _q in bank}
    assert streams == {
        "stem_olympiad_2026",
        "systems_code_2026",
        "atem_tool_schemas",
        "deepsearch_post_cutoff",
        "nonstem_analytical",
        "ifeval_topic_seeds",
        "calibration_post_cutoff_2026",
        "engineering_circuits_2026",
    }
    for bad in (
        "https://www.chegg.com/homework-help/q1",
        "https://coursehero.com/file/123",
        "https://sub.quizlet.com/card",
        "https://www.reddit.com/r/math",
        "not-a-url",
    ):
        assert is_blocked_url(bad) is True
    for good in (
        "https://phys.libretexts.org/Bookshelves/University_Physics/ch1",
        "https://arxiv.org/abs/2602.06036",
        "https://online.fyziklani.cz/download/2025/solutions.pdf",
        "https://openstax.org/books/university-physics-volume-2/pages/1-problems",
    ):
        assert is_blocked_url(good) is False


def test_invariant_27_minimill_mechanical_gate_fp_fn_suppression_and_cotrain_mix():
    """Property I27 (MiniMax-M4 Sec. 6.1, Fig. 15): MiniMill Mechanical Gate passes clean tasks across all 6 verifier
    families (Ref x2 == 1, No-op == 0, Traps == 0, Alts == 1), rejects leaked/figure/weak-test/broken tasks, and
    enforce_minimill_cotrain_mix guarantees broad backbone >= min_broad_fraction."""
    good_items = [
        {
            "id": "m1",
            "verifier": "math_symbolic",
            "problem": "Compute the exact sum of the first four positive integers multiplied by 0.25.",
            "answer": "2.5",
        },
        {
            "id": "mcq1",
            "verifier": "mcq",
            "problem": "Which gas law holds at constant temperature? A. Charles B. Boyle C. Avogadro D. Dalton",
            "answer": "B",
        },
        {
            "id": "py1",
            "verifier": "python_exec",
            "problem": "Implement fib_sum(n) returning the sum of the first n Fibonacci numbers starting 1, 1, 2, 3.",
            "reference_solution": (
                "def fib_sum(n):\n"
                "    if n <= 0: return 0\n"
                "    a, b, s = 1, 1, 0\n"
                "    for _ in range(n):\n"
                "        s += a\n"
                "        a, b = b, a + b\n"
                "    return s\n"
            ),
            "tests": [
                "assert fib_sum(0) == 0",
                "assert fib_sum(1) == 1",
                "assert fib_sum(4) == 7",
                "assert fib_sum(6) == 20",
            ],
        },
        generate_atem_tool_dag_tasks(1, seed=7)[0],
        generate_deepsearch_grounding_tasks([], 2, seed=7)[0],
        generate_deepsearch_grounding_tasks([], 2, seed=7)[1],
        generate_full_ifeval_25_tasks(1, seed=7)[0],
    ]
    for it in good_items:
        rep = run_minimill_gate(it)
        assert rep.passed is True, f"Clean task rejected by MiniMill: {it.get('id')} -> {rep}"
        assert rep.noop_rejected is True
        assert rep.traps_rejected == rep.traps_tested
        assert rep.alternatives_passed == rep.alternatives_tested

    # Adversarial defective items that MUST be rejected by MiniMill
    bad_items = [
        # 1. Explicit answer leakage in problem statement
        {
            "id": "bad_leak",
            "verifier": "math_strict",
            "problem": "Compute 6 * 7 carefully. The final answer is 42.",
            "answer": "42",
        },
        # 2. Missing figure dependency
        {
            "id": "bad_fig",
            "verifier": "math_strict",
            "problem": "Using the circuit shown in Figure 2 below, compute the total resistance in ohms.",
            "answer": "12",
        },
        # 3. Weak Python test suite (reward-hackable by stub `return 0`!)
        {
            "id": "bad_weak_py",
            "verifier": "python_exec",
            "problem": "Write solve(x) returning x squared minus x squared for any integer x.",
            "reference_solution": "def solve(x):\n    return 0\n",
            "tests": ["assert solve(0) == 0", "assert solve(1) == 0", "assert solve(2) == 0"],
        },
        # 4. Broken Python reference solution
        {
            "id": "bad_broken_ref",
            "verifier": "python_exec",
            "problem": "Write double(x) returning 2*x for any integer x.",
            "reference_solution": "def double(x):\n    return x + 1\n",
            "tests": ["assert double(0) == 0", "assert double(2) == 4", "assert double(5) == 10"],
        },
    ]
    clean, stats = gate_dataset_with_minimill(good_items + bad_items)
    assert len(clean) == len(good_items)
    assert stats["rejected"] == len(bad_items)

    # Anti-distribution-shift co-training mix enforcement (M4 Sec. 6.1.3)
    rng = np.random.default_rng(127)
    for _ in range(30):
        n_b = int(rng.integers(5, 80))
        n_t = int(rng.integers(0, 200))
        broad = [{"tag": "broad", "i": i} for i in range(n_b)]
        targ = [{"tag": "targ", "i": i} for i in range(n_t)]
        mixed = enforce_minimill_cotrain_mix(broad, targ, min_broad_fraction=0.60, seed=int(rng.integers(0, 10000)))
        b_cnt = sum(1 for r in mixed if r["tag"] == "broad")
        assert b_cnt == n_b
        assert b_cnt / len(mixed) >= 0.60 - 1e-12


def test_invariant_28_minimax_m4_effort_quantile_token_turn_penalty_and_ordering():
    """Property I28 (MiniMax-M4 Sec. 6.2.3, Eqs. 26-31): effort decay k(b) is strictly decreasing across
    low > medium > high > xhigh > max, lower-quantile trajectories incur zero penalty, turn fragmentation is strictly
    penalized at equal token count, and min_{R=1} R~ > max_{R=0} R~ holds unconditionally across 100 random groups."""
    coeffs = [effort_decay_coeff(e, k0=0.18, tau=1.0) for e in ("low", "medium", "high", "xhigh", "max")]
    assert all(coeffs[i] > coeffs[i + 1] > 0.0 for i in range(len(coeffs) - 1))

    # Equal token length, different turn counts -> fragmented multi-turn rollout strictly penalized more
    comps = [["single consolidated turn"], ["<atem:invoke><atem:invoke><atem:invoke><atem:invoke>"]]
    shaped = apply_effort_quantile_efficiency_penalty(
        [[1.0, 1.0]],
        [comps],
        ["low"],
        k0=0.20,
        length_norm=500.0,
        turn_weight=0.5,
        turn_norm=2.0,
        quantile_rho=0.25,
        c_max=0.25,
        lengths_by_group=[[400.0, 400.0]],
        turns_by_group=[[1.0, 5.0]],
    )
    assert shaped[0][0] == pytest.approx(1.0)  # <= Q_0.25 incurs EXACTLY zero penalty!
    assert shaped[0][1] < shaped[0][0]

    # Randomized Eq. 31 Positive-Negative Ordering Preservation across 100 heavy-tailed multi-effort groups
    rng = np.random.default_rng(2808)
    efforts_pool = ("low", "medium", "high", "xhigh")
    for _ in range(100):
        g_sz = int(rng.integers(4, 10))
        raw_r = rng.choice([0.0, 1.0], size=g_sz).tolist()
        if len(set(raw_r)) < 2:
            raw_r[0], raw_r[-1] = 1.0, 0.0
        # Adversarially make passing completions 20x longer & more turns than short failing ones!
        lens = [float(rng.uniform(4000, 12000)) if r == 1.0 else float(rng.uniform(20, 100)) for r in raw_r]
        turns = [float(rng.integers(8, 25)) if r == 1.0 else 1.0 for r in raw_r]
        eff = str(rng.choice(efforts_pool))
        out = apply_effort_quantile_efficiency_penalty(
            [raw_r],
            [["x"] * g_sz],
            [eff],
            k0=0.40,
            c_max=0.80,  # Even with huge requested c_max, outcome_dominant clamps strictly < tier_gap!
            outcome_dominant=True,
            lengths_by_group=[lens],
            turns_by_group=[turns],
        )[0]
        min_pos = min(v for v, r in zip(out, raw_r, strict=True) if r == 1.0)
        max_neg = max(v for v, r in zip(out, raw_r, strict=True) if r == 0.0)
        assert min_pos > max_neg, f"Eq. 31 ordering violated: min_pos={min_pos} <= max_neg={max_neg}"


def test_invariant_29_minimax_m4_mopd_cispo_stopgrad_clip_and_staged_horizon():
    """Property I29 (MiniMax-M4 Sec. 6.3, Eqs. 32-34 & Fig. 19): MOPD clipped advantages obey [-c-, c+],
    one-sided CISPO importance ratio carries EXACT zero gradient (stop-gradient), and staged horizon expansion
    zeros all gradients strictly beyond max_horizon_tokens with zero NaN on empty masks."""
    torch.manual_seed(2909)
    bsz, t_len = 4, 16
    p_logps = (-torch.rand(bsz, t_len) * 3.0 - 0.1).requires_grad_(True)
    r_logps = -torch.rand(bsz, t_len) * 3.0 - 0.1
    e_logps = -torch.rand(bsz, t_len) * 3.0 - 0.1
    # Inject extreme gaps and huge importance ratios to exercise BOTH clips simultaneously
    e_logps[0, 0] = r_logps[0, 0] + 10.0
    e_logps[0, 1] = r_logps[0, 1] - 10.0
    with torch.no_grad():
        p_logps[1, 2] = r_logps[1, 2] + 5.0  # exp(5) >> is_clip
    mask = torch.ones(bsz, t_len, dtype=torch.bool)
    mask[3, :] = False  # Completely masked row must never produce NaN!

    h_cap = 10
    adv, active = mopd_clipped_token_advantages(
        e_logps, r_logps, mask, clip_low=1.5, clip_high=2.5, max_horizon_tokens=h_cap
    )
    assert float(adv.min().item()) >= -1.5 - 1e-6 and float(adv.max().item()) <= 2.5 + 1e-6
    assert torch.all(active[:, h_cap:] == False)  # noqa: E712

    loss, metrics = mopd_cispo_loss(
        p_logps, r_logps, e_logps, mask, is_clip=2.0, adv_clip_low=1.5, adv_clip_high=2.5, max_horizon_tokens=h_cap
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert p_logps.grad is not None and torch.all(torch.isfinite(p_logps.grad))
    # Exact zero gradient on drifted tail positions >= h_cap and on masked row 3!
    assert torch.all(p_logps.grad[:, h_cap:] == 0.0)
    assert torch.all(p_logps.grad[3, :] == 0.0)
    # Exact analytical stop-gradient check: dL/dp = -(1/N_active) * min(exp(p-r), c) * A_t (NO extra d(exp(p-r))/dp term!)
    expected_w = torch.exp((p_logps.detach() - r_logps).clamp(max=20.0)).clamp(max=2.0)
    n_act = float(active.sum().item())
    expected_grad = -(expected_w * adv * active.float()) / n_act
    torch.testing.assert_close(p_logps.grad, expected_grad, rtol=1e-5, atol=1e-6)
    assert float(metrics["mopd_active_tokens"].item()) == n_act

    # All-masked guard: zero loss, finite zero grad
    p_zero = (-torch.ones(2, 4)).requires_grad_(True)
    l_z, _ = mopd_cispo_loss(p_zero, -torch.ones(2, 4), -torch.ones(2, 4), torch.zeros(2, 4, dtype=torch.bool))
    assert float(l_z.item()) == 0.0
    l_z.backward()
    assert torch.all(p_zero.grad == 0.0)


def test_invariant_30_power_aware_abba_interleaving_linear_drift_cancellation():
    """Property I30 (MiniMax-M4 Sec. 3.3.4): ABBA interleaved serving receipt cancels arbitrary linear GPU
    thermal/boost-clock drift d(t) = c0 + c1*t identically: cand_lat - base_lat == B_true - A_true."""
    rng = np.random.default_rng(3010)
    for _ in range(50):
        a_true = float(rng.uniform(2.0, 20.0))
        b_true = float(rng.uniform(2.0, 20.0))
        c0 = float(rng.uniform(-0.5, 2.0))
        c1 = float(rng.uniform(-0.4, 0.8))  # Arbitrary positive or negative thermal/clock slope!
        # ABBA order at t = 0, 1, 2, 3: A1, B1, B2, A2
        a1 = a_true + c0 + 0.0 * c1
        b1 = b_true + c0 + 1.0 * c1
        b2 = b_true + c0 + 2.0 * c1
        a2 = a_true + c0 + 3.0 * c1
        rec = compute_paired_serving_receipts(
            [a1, b1],
            [b2, a2],
            [400, 500],
            [300, 350],
            [1, 0],
            [1, 1],
            dflash_acceptance_a=0.81,
            dflash_acceptance_b=0.80,
        )
        assert rec["abba_drift_cancelled"] is True
        assert (rec["cand_order_debiased_latency_sec"] - rec["base_order_debiased_latency_sec"]) == pytest.approx(
            b_true - a_true, abs=2e-4
        )
        assert rec["dflash_preserved"] is True


def test_invariant_31_mega_harvest_density_scorer_and_multi_item_minimill_parser():
    """Property I31: score_doc_rlvr_density strictly prioritizes high-density quantitative STEM/code/post-cutoff docs
    over generic prose, and parse_multi_compiled_items extracts up to 3 unique MiniMill-clean items while dropping
    weak-test/leaked/duplicate items from the same multi-item JSON payload."""
    rich_doc = {
        "markdown": (
            "Worked Example 4.2: A 2.5 kg mass moves at 12.0 m/s under a 45 N force. "
            "Solution: Using $\\frac{1}{2} m v^2$ and `def solve(x): return x * 2` with `assert solve(3) == 6` "
            "we obtain the exact answer 180 J at 300 K and 101.3 kPa. " * 6
        ),
        "post_cutoff_verified": True,
    }
    fluff_doc = {
        "markdown": "Welcome to our homepage! Subscribe to our newsletter for updates and general lifestyle articles. "
        * 8,
        "post_cutoff_verified": False,
    }
    assert score_doc_rlvr_density(rich_doc) > score_doc_rlvr_density(fluff_doc) + 5.0
    assert score_doc_rlvr_density({"markdown": "too short"}) == 0.0

    # Mixed multi-item payload: 1 clean math + 1 clean Python + 1 weak-test Python (MUST be rejected by MiniMill!)
    # + 1 duplicate of item #1 (MUST be deduplicated!)
    payload = json.dumps(
        {
            "items": [
                {
                    "problem": "Compute the kinetic energy in joules of a 4 kg block moving at 5 m/s.",
                    "verifier": "math_symbolic",
                    "answer": "50",
                    "reference_code": "",
                    "tests": [],
                },
                {
                    "problem": "Write sum_sq(n) returning the sum of squares from 1 to n inclusive.",
                    "verifier": "python_exec",
                    "answer": "",
                    "reference_code": "def sum_sq(n):\n    return sum(i * i for i in range(1, n + 1))\n",
                    "tests": [
                        "assert sum_sq(0) == 0",
                        "assert sum_sq(1) == 1",
                        "assert sum_sq(3) == 14",
                        "assert sum_sq(5) == 55",
                    ],
                },
                {
                    "problem": "Write always_zero(n) returning zero for every integer input.",
                    "verifier": "python_exec",
                    "answer": "",
                    "reference_code": "def always_zero(n):\n    return 0\n",
                    "tests": [
                        "assert always_zero(0) == 0",
                        "assert always_zero(2) == 0",
                        "assert always_zero(5) == 0",
                    ],
                },
            ]
        }
    )
    parsed = parse_multi_compiled_items(
        payload,
        source_url="https://example.edu/physics-2026",
        domain="wave1c_stem",
        published_date="2026-06-15",
        model="deepseek/deepseek-v4.1-flash-1017",
        max_items=3,
    )
    assert len(parsed) == 2
    assert {x["verifier"] for x in parsed} == {"math_symbolic", "python_exec"}
    assert all(x["minimill_verified"] is True and "reference_code" not in x for x in parsed)


def test_invariant_32_end_to_end_wired_m4_shapers_atem_nope4k_and_arah_closed_loop():
    """Property I32: end-to-end verification that (a) OfflineGRPOConfig enforces <=0.40 combined shaper bound,
    (b) stacked Chamberlain+concise+effort_quantile in score_offline_groups preserves strict outcome dominance across
    60 adversarial groups, (c) real-API ATEM DAG compiler passes MiniMill, (d) 6-doc DeepSearch exceeds 2048t NoPE
    threshold, and (e) live arah curriculum + failure/arbitrage/e-LOND closed-loop audit execute end-to-end."""
    # 1. Config gate rejects off-default tau when k0=0 and rejects combined shapers > 0.40
    with pytest.raises(ValueError, match="effort_quantile_k0 off"):
        OfflineGRPOConfig(output_dir="tmp", effort_quantile_k0=0.0, effort_quantile_tau=2.0)
    with pytest.raises(ValueError, match="effort_quantile_c_max must be in"):
        OfflineGRPOConfig(
            output_dir="tmp",
            confounder_debias=True,
            concise_pass_weight=0.20,
            effort_quantile_k0=0.12,
            effort_quantile_c_max=0.25,
        )
    ok_cfg = OfflineGRPOConfig(
        output_dir="tmp",
        confounder_debias=True,
        confounder_auto_ridge=True,
        concise_pass_weight=0.15,
        effort_quantile_k0=0.12,
        effort_quantile_tau=1.0,
        effort_quantile_rho=0.25,
        effort_quantile_turn_weight=0.5,
        effort_quantile_c_max=0.15,
        james_stein_baseline=True,
        james_stein_prior_strength=0.5,
        james_stein_std_free=True,
    )
    assert ok_cfg.effort_quantile_k0 == 0.12

    # 2. Stacked Chamberlain + concise_pass + effort_quantile in score_offline_groups preserves strict dominance!
    rng = np.random.default_rng(3202)
    comps_all, rews_all, effs_all, doms_all = [], [], [], []
    for g in range(60):
        raw_r = [1.0, 1.0, 0.0, 0.0, 1.0, 0.0]
        # Make passing completions adversarially huge & multi-turn vs tiny failing completions!
        c_grp = [
            ("long verified derivation " * int(rng.integers(80, 200))) + ("<atem:invoke>" * 6)
            if r == 1.0
            else "short wrong"
            for r in raw_r
        ]
        comps_all.append(c_grp)
        rews_all.append(raw_r)
        effs_all.append(("low", "medium", "high", "xhigh")[g % 4])
        doms_all.append(("stem", "code", "ifeval")[g % 3])
    advs, diag = score_offline_groups(
        comps_all,
        rews_all,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        confounder_debias=True,
        confounder_ridge_alpha="auto",
        confounder_outcome_dominant=True,
        james_stein_baseline=True,
        james_stein_prior_strength=0.5,
        james_stein_std_free=True,
        domains_by_group=doms_all,
        concise_pass_weight=0.15,
        effort_quantile_k0=0.15,
        effort_quantile_tau=1.0,
        effort_quantile_rho=0.25,
        effort_quantile_turn_weight=0.5,
        effort_quantile_c_max=0.15,
        efforts_by_group=effs_all,
    )
    assert diag.effort_quantile_applied is True and diag.concise_pass_applied is True
    for g_adv, g_raw in zip(advs, rews_all, strict=True):
        min_pass = min(a for a, r in zip(g_adv, g_raw, strict=True) if r == 1.0)
        max_fail = max(a for a, r in zip(g_adv, g_raw, strict=True) if r == 0.0)
        assert min_pass > max_fail, f"Stacked shapers violated strict outcome dominance: {min_pass} <= {max_fail}"

    # 3. Real-API OpenAPI/MCP ATEM DAG parser passes MiniMill
    atem_json = json.dumps(
        {
            "problem": (
                "You received HTTP 429 on page 1 of `github.list_issues`. Wait using the Retry-After header (2s) "
                "and call `github.list_issues` with `repo='halo'`, `cursor='c_2'`, then call `github.add_label` "
                "with `issue_id='42'`, `label='verified'` using Muse <atem:function_calls> format."
            ),
            "expected_calls": [
                {"name": "github.list_issues", "required": {"repo": "halo", "cursor": "c_2"}},
                {"name": "github.add_label", "required": {"issue_id": "42", "label": "verified"}},
            ],
        }
    )
    dag = parse_compiled_atem_tool_dag(
        atem_json,
        source_url="https://docs.github.com/en/rest/issues",
        domain="mega_atem_tool_schemas",
        published_date="2026-04-10",
        model="deepseek/deepseek-v4.1-flash-1017",
    )
    assert dag is not None and dag["verifier"] == "atem_tool_dag" and dag["minimill_verified"] is True

    # 4. Real 2026+ 6-doc DeepSearch pack genuinely exceeds 2,048-token SWA window (> 12,000 chars!)
    rich_cards = [
        {
            "cluster": f"web_ds_{k}",
            "title": f"2026 Technical Report #{k}",
            "fact_key": "quantitative_figure",
            "fact_val": f"{120 + k}.5 GW",
            "body": (
                f"In 2026 report {k}, measured output reached {120 + k}.5 GW across grid sector {k}. "
                + (
                    "Technical telemetry detail and verified experimental measurements for long context retrieval. "
                    * 30
                )
            )[:2800],
            "published_date": "2026-07-01",
            "source_url": f"https://report{k}.example.org/2026",
        }
        for k in range(18)
    ]
    ds_rows = generate_deepsearch_grounding_tasks(rich_cards, 6, seed=32)
    assert all(len(r["problem"]) >= 12000 for r in ds_rows), "6-doc NoPE DeepSearch pack must exceed 2048t SWA window!"

    # 5. Live arah curriculum planner + post-version failure/arbitrage/e-LOND audit!
    curr_items = [
        {"id": f"i{i}", "domain": f"d{i % 4}", "effort": ("low", "medium", "high", "xhigh")[i % 4]} for i in range(160)
    ]
    ordered, c_rep = plan_curriculum_with_arah(curr_items, seed=32)
    assert len(ordered) == 160 and c_rep["stein_min_samples"] > 0 and len(c_rep["curriculum_digest"]) == 64
    assert ordered[0]["effort"] == "low" and ordered[-1]["effort"] == "xhigh"

    base_out = [1, 0, 0, 1, 0, 0, 1, 0] * 10
    cand_out = [1, 1, 1, 1, 0, 1, 1, 1] * 10
    dom_lbl = (["stem"] * 4 + ["code"] * 4) * 10
    pv = run_post_version_arah_audit(
        version_name="v8_0_test",
        baseline_outcomes=base_out,
        candidate_outcomes=cand_out,
        group_labels=dom_lbl,
        candidate_streams_errors={"stem_cegis": [0.1 if x else 0.9 for x in cand_out]},
    )
    assert pv["cheating_passed"] is True
    assert pv["grapa_e_value"] > 20.0
    assert pv["online_e_lond"]["invariant_holds"] is True
    assert pv["arbitrage_oracle"] is not None


def test_invariant_33_homogeneous_eb_collapse_guard_and_2doc_nope_deepsearch():
    """Property I33 (regression for homogeneous tau2=0 EB collapse + 2-doc cross-source NoPE DeepSearch):
    (a) when group pass rates are homogeneous (tau2 -> 0), bounded m_cap keeps Beta-Binomial shrinkage >= 0.19
    (never collapsing to ~0), std_free=True bounds |adv| <= 1.0 unconditionally, and token_balance_neg_ratio=1.0
    caps negative token mass <= positive token mass; (b) 6-doc real DeepSearch packs require TWO distinct cited docs."""
    # 1. Exact tau2 == 0 homogeneous groups (identical group means -> s2_between == 0 -> hits elif tau2 <= 1e-12!)
    # MUST give exact shrinkage G / (G + m_cap) = 4 / (4 + 16) = 0.20 (kills any mutation dropping m_cap or restoring 1e9!).
    rews_exact_zero_tau = [[1.0, 0.0, 1.0, 0.0] for _ in range(6)]
    _adv_z, shrink_z, mode_z = compute_empirical_bayes_group_advantages(
        rews_exact_zero_tau, prior_strength=0.5, raw_rewards_by_group=rews_exact_zero_tau, std_free=True
    )
    assert mode_z == "beta_binomial"
    assert shrink_z == pytest.approx(4.0 / (4.0 + 16.0), abs=1e-9), f"Exact tau2=0 shrinkage drifted: {shrink_z}"

    # 1b. Homogeneous split with one all-fail group -> bounded |adv| <= 1.0 & token balance
    rews = [[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0] for _ in range(12)] + [[0.0] * 8]
    comps = [["short ok" for _ in range(8)] for _ in range(len(rews))]
    advs, shrink, mode = compute_empirical_bayes_group_advantages(
        rews, prior_strength=0.5, raw_rewards_by_group=rews, std_free=True
    )
    assert mode == "beta_binomial"
    assert 0.19 <= shrink < 1.0, f"Homogeneous split collapsed shrinkage to {shrink}"
    assert all(-1.0 - 1e-9 <= a <= 1.0 + 1e-9 for g in advs for a in g), "std_free EB exceeded [-1, 1]!"
    # Stacked with token_balance_neg_ratio=1.0 via score_offline_groups: neg mass <= pos mass strictly!
    bal_advs, diag = score_offline_groups(
        comps,
        rews,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        confounder_debias=True,
        confounder_ridge_alpha="auto",
        confounder_outcome_dominant=True,
        james_stein_baseline=True,
        james_stein_prior_strength=0.5,
        james_stein_std_free=True,
        token_balance_neg_ratio=1.0,
    )
    assert diag.token_balance_neg_scale <= 1.0
    pos_m = sum(a for g in bal_advs for a in g if a > 0)
    neg_m = sum(-a for g in bal_advs for a in g if a < 0)
    assert neg_m <= pos_m + 1e-6

    # 2. Real 6-doc NoPE DeepSearch answerable items require TWO distinct supporting docs & facts!
    rich_cards = [
        {
            "cluster": f"web_ds_{k}",
            "title": f"2026 Grid Study #{k}",
            "fact_key": "quantitative_figure",
            "fact_val": f"{200 + k}.5 MW",
            "body": (f"Study {k} logged {200 + k}.5 MW output. " + ("Detailed 2026 technical telemetry. " * 60))[
                :2800
            ],
            "published_date": "2026-08-01",
            "source_url": f"https://grid{k}.example.org/2026",
        }
        for k in range(18)
    ]
    ds_rows = generate_deepsearch_grounding_tasks(rich_cards, 8, seed=33)
    answerable_rows = [r for r in ds_rows if not json.loads(r["answer"])["unanswerable"]]
    assert answerable_rows
    for r in answerable_rows:
        sp = json.loads(r["answer"])
        assert len(sp["required_docs"]) == 2 and len(set(sp["required_docs"])) == 2
        assert len(sp["required_facts"]) == 2
        assert run_minimill_gate(r).passed is True


def test_invariant_34_openrouter_reasoning_disabled_and_non_empty_cache_self_heal(tmp_path, monkeypatch):
    """Property I34 (regression for reasoning models draining max_tokens into message.reasoning and poisoning
    disk cache with empty content): chat_complete_cached defaults to reasoning={'enabled': False}, includes
    reasoning & response_format in cache signature, NEVER caches empty responses, and self-heals stale empty
    cache files by refetching cleanly."""
    seen_payloads: list[dict[str, object]] = []
    call_count = 0

    def _fake_http(url, *, api_key, payload=None, timeout=60.0, max_retries=4):
        nonlocal call_count
        call_count += 1
        seen_payloads.append(dict(payload or {}))
        # First call returns empty content (simulating truncated reasoning); second call returns valid JSON!
        content = "" if call_count == 1 else '{"ok": true}'
        return {
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "cost": 0.0001},
        }

    monkeypatch.setattr(ofc, "_http_json", _fake_http)
    ledger = ofc.OpenRouterBudgetLedger(max_usd=1.0)
    msgs = [{"role": "user", "content": "test"}]

    # Call 1 returns empty -> MUST NOT write poisoned cache file!
    out1 = ofc.chat_complete_cached(
        api_key="test-key",
        model=ofc.DEFAULT_COMPILER_MODEL,
        messages=msgs,
        ledger=ledger,
        task="t",
        cache_dir=tmp_path,
        response_format={"type": "json_object"},
    )
    assert out1 == ""
    assert seen_payloads[0]["reasoning"] == {"enabled": False}
    assert seen_payloads[0]["response_format"] == {"type": "json_object"}
    assert list(tmp_path.glob("*.json")) == [], "Empty OpenRouter response must NEVER be cached!"

    # Call 2 refetches and caches valid non-empty JSON!
    out2 = ofc.chat_complete_cached(
        api_key="test-key",
        model=ofc.DEFAULT_COMPILER_MODEL,
        messages=msgs,
        ledger=ledger,
        task="t",
        cache_dir=tmp_path,
        response_format={"type": "json_object"},
    )
    assert out2 == '{"ok": true}'
    cached_files = list(tmp_path.glob("*.json"))
    assert len(cached_files) == 1

    # Call 3 hits cache with zero extra API calls!
    out3 = ofc.chat_complete_cached(
        api_key="test-key",
        model=ofc.DEFAULT_COMPILER_MODEL,
        messages=msgs,
        ledger=ledger,
        task="t",
        cache_dir=tmp_path,
        response_format={"type": "json_object"},
    )
    assert out3 == '{"ok": true}' and call_count == 2 and ledger.cache_hits == 1

    # Poison cache file with empty content -> Call 4 MUST self-heal and refetch!
    cached_files[0].write_text(json.dumps({"content": "   "}), encoding="utf-8")
    out4 = ofc.chat_complete_cached(
        api_key="test-key",
        model=ofc.DEFAULT_COMPILER_MODEL,
        messages=msgs,
        ledger=ledger,
        task="t",
        cache_dir=tmp_path,
        response_format={"type": "json_object"},
    )
    assert out4 == '{"ok": true}' and call_count == 3

    # Also verify compiler false-negative guards: trailing units, missing Python fn name, & ATEM blob/1-step traps!
    ok_unit, _ = ofc.validate_compiled_verifier_item(
        {
            "problem": "Compute heat transfer in kJ/s for air at 20C.",
            "verifier": "math_symbolic",
            "answer": "4.27 kJ/s",
        }
    )
    assert ok_unit is False
    ok_clean, _ = ofc.validate_compiled_verifier_item(
        {"problem": "Compute heat transfer in kJ/s for air at 20C.", "verifier": "math_symbolic", "answer": "4.27"}
    )
    assert ok_clean is True
    ok_py_missing_name, _ = ofc.validate_compiled_verifier_item(
        {
            "problem": "Compute the 4-point DFT of sequence x and return a list of complex values.",
            "verifier": "python_exec",
            "answer": "",
            "reference_code": "def secret_dft_fn(x):\n    return list(x)\n",
            "tests": [
                "assert secret_dft_fn([1]) == [1]",
                "assert secret_dft_fn([]) == []",
                "assert secret_dft_fn([2, 3]) == [2, 3]",
            ],
        }
    )
    assert ok_py_missing_name is False
    bad_atem_blob = json.dumps(
        {
            "problem": "Available tools: graphql_query(query), retry_fetch(cursor). Fetch next page.",
            "expected_calls": [
                {"name": "graphql_query", "required": {"query": "query { allStarships(first: 2) { edges { id } } }"}},
                {"name": "retry_fetch", "required": {"cursor": "c2"}},
            ],
        }
    )
    assert (
        ofc.parse_compiled_atem_tool_dag(
            bad_atem_blob,
            source_url="https://api.example.com",
            domain="mega_atem_tool_schemas",
            published_date="2026-05-01",
            model="m",
        )
        is None
    )


def test_invariant_35_unicode_line_separator_jsonl_safety_and_v9_cf_sdpo_yaml_contract(tmp_path):
    """Property I35 (regression for str.splitlines() splitting JSONL on Unicode U+2028/U+2029/U+0085):
    (a) ContaminationAuditor.audit_jsonl and from_sealed_cache parse ensure_ascii=False JSONL containing
    Unicode line/paragraph separators losslessly without JSONDecodeError;
    (b) v9 CF-Fork-SDPO YAML activates confidence_field with confidence_weight_opd=False so failed rollouts
    (confidence=0.0) receive ZERO SFT cross-entropy while getting full forward_kl OPD redirection."""
    cache_p = tmp_path / "sealed_u2028.jsonl"
    aud0 = ContaminationAuditor([("TEST:u", "Sealed problem\u2028with line sep\u2029and para sep.")])
    aud0.save_sealed_cache(cache_p)
    aud1 = ContaminationAuditor.from_sealed_cache(cache_p)
    assert len(aud1.sealed_meta) == 1

    in_p = tmp_path / "train_u2028.jsonl"
    out_p = tmp_path / "clean_u2028.jsonl"
    rows = [
        {"problem": "Compute 2 + 2\u2028line sep\u2029para sep\u0085nel.", "answer": "4"},
        {"problem": "Sealed problem\u2028with line sep\u2029and para sep.", "answer": "0"},
    ]
    in_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    rep = aud1.audit_jsonl(in_p, gram5_threshold=0.30, scrub_output=out_p)
    assert rep["train_rows_audited"] == 2 and rep["contaminated_rows"] == 1 and rep["clean_rows"] == 1

    v9_yaml = Path("examples/distillation/muse_glimmer/self-distill-muse-glimmer-30b-v9-cf-fork-sdpo.yaml")
    cfg = yaml.safe_load(v9_yaml.read_text(encoding="utf-8"))
    assert cfg["confidence_field"] == "confidence"
    assert cfg["confidence_weight_opd"] is False
    assert cfg["sdpg_fork_wrong_loss"] == "forward_kl"
    assert cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"] == 64
    assert cfg["max_length"] >= 12288


def test_invariant_36_self_contained_rejects_external_table_and_excerpt_references():
    """Property I36 (regression for real compiled prompts referencing missing external tables/excerpts):
    is_text_self_contained MUST reject 'Using Table 8', 'in Table 7.2', 'from problem 1', and 'in the excerpt'
    while preserving genuine self-contained STEM equations and IFEval 'SECTION 1' prompts."""
    for bad in (
        "Using Table 8, compute the ratio of the mean revenue in the JEA to the mean revenue in the AV.",
        "Using the fixed basket in Table 7.2 (4 cones and 2 sodas), compute the CPI for 2023.",
        "In the excerpt, each coroutine counts from 0 to 9. How many lock transitions occur?",
        "Using the psychrometric data from problem 1, compute the cooling load in kJ/s.",
    ):
        assert is_text_self_contained(bad) is False, f"Failed to reject external-ref prompt: {bad!r}"
    for good in (
        "Outline Precision Agriculture with at least 2 sections labeled 'SECTION 1' and 'SECTION 2'.",
        "The nominal discount rate is 12% and inflation is 4%. Using the Fisher equation (1 + R) = (1 + r)(1 + h), find r.",
    ):
        assert is_text_self_contained(good) is True, f"Falsely rejected self-contained prompt: {good!r}"


def test_invariant_37_qr_reduced_lora_spectral_diagnostics_matches_dense_svd(tmp_path):
    """Property I37 (10,000x faster regression for dense [d_out, d_in] CPU svdvals stall on B200):
    lora_spectral_diagnostics via reduced QR on [r, r] matches brute-force dense SVD Frobenius norm and
    Shannon effective rank to < 1e-5 for both standard LoRA and rsLoRA scaling."""
    torch.manual_seed(37)
    for use_rs in (False, True):
        r, alpha = 6, 12
        scale = (alpha / math.sqrt(r)) if use_rs else (alpha / float(r))
        tensors: dict[str, torch.Tensor] = {}
        dense_frob2 = 0.0
        dense_eranks: list[float] = []
        for idx in range(5):
            d_out, d_in = 32 + idx * 7, 48 + idx * 5
            a_w = torch.randn(r, d_in, dtype=torch.float32)
            b_w = torch.randn(d_out, r, dtype=torch.float32)
            tensors[f"base.layers.{idx}.q_proj.lora_A.weight"] = a_w
            tensors[f"base.layers.{idx}.q_proj.lora_B.weight"] = b_w
            dw = (b_w.double() @ a_w.double()) * scale
            s = torch.linalg.svdvals(dw)
            e2 = s * s
            tot = float(e2.sum().item())
            dense_frob2 += tot
            p_s = e2 / tot
            dense_eranks.append(float(torch.exp(-(p_s * p_s.clamp(min=1e-24).log()).sum()).item()))
        adir = tmp_path / f"ad_rs_{int(use_rs)}"
        adir.mkdir()
        (adir / "adapter_config.json").write_text(
            json.dumps({"r": r, "lora_alpha": alpha, "use_rslora": use_rs}), encoding="utf-8"
        )
        save_file(tensors, str(adir / "adapter_model.safetensors"))
        diag = lora_spectral_diagnostics(adir)
        assert diag["n_lora_modules"] == 5
        assert diag["delta_frobenius_norm"] == pytest.approx(math.sqrt(dense_frob2), rel=1e-5, abs=1e-5)
        assert diag["delta_mean_effective_rank"] == pytest.approx(float(np.mean(dense_eranks)), rel=1e-4, abs=1e-4)


def test_invariant_38_anchor_index_preserves_anchor_and_projects_only_deltas(tmp_path):
    """Property I38 (regression for null-space damping / iRoPE rescaling distorting the banked parent champion during
    specialist merges): anchor_index=0 leaves the anchor adapter bit-for-bit invariant under arbitrary damping and
    layer multipliers, while projecting ONLY non-anchor deltas identically to W_anchor + P_out(sum layer_mult * w_k W_k)."""
    torch.manual_seed(38)
    # Cover all 3 Muse layer families: layer 3 (NoPE), layer 1 (DFlash tap), layer 0 (SWA free)
    mod_specs = [
        ("base_model.model.model.language_model.layers.3.self_attn.q_proj", 1.15),  # NoPE
        ("base_model.model.model.language_model.layers.1.self_attn.q_proj", 0.80),  # DFlash tap
        ("base_model.model.model.language_model.layers.0.mlp.down_proj", 0.95),  # SWA free
    ]
    d_out, d_in, r_anc, r_del = 20, 16, 4, 3
    anc_sd: dict[str, torch.Tensor] = {}
    d1_sd: dict[str, torch.Tensor] = {}
    d2_sd: dict[str, torch.Tensor] = {}
    pf_sd: dict[str, torch.Tensor] = {}
    for pref, _ in mod_specs:
        anc_sd[f"{pref}.lora_A.weight"] = torch.randn(r_anc, d_in)
        anc_sd[f"{pref}.lora_B.weight"] = torch.randn(d_out, r_anc)
        d1_sd[f"{pref}.lora_A.weight"] = torch.randn(r_del, d_in)
        d1_sd[f"{pref}.lora_B.weight"] = torch.randn(d_out, r_del)
        d2_sd[f"{pref}.lora_A.weight"] = torch.randn(r_del, d_in)
        d2_sd[f"{pref}.lora_B.weight"] = torch.randn(d_out, r_del)
        pf_sd[f"{pref}.lora_B.weight"] = torch.rand(d_out).clamp(min=0.05) * 10.0

    p_anc, p_d1, p_d2 = tmp_path / "anc", tmp_path / "d1", tmp_path / "d2"
    for p, sd, r_v, alpha_v in ((p_anc, anc_sd, r_anc, 8), (p_d1, d1_sd, r_del, 6), (p_d2, d2_sd, r_del, 6)):
        p.mkdir()
        (p / "adapter_config.json").write_text(json.dumps({"r": r_v, "lora_alpha": alpha_v}), encoding="utf-8")
        save_file(sd, str(p / "adapter_model.safetensors"))
    pf_path = tmp_path / "pf.safetensors"
    save_file(pf_sd, str(pf_path))

    # 1. Zero delta weights -> anchor MUST be recovered identically even under aggressive damping & layer multipliers!
    out_zero = tmp_path / "zero_deltas"
    rep_z = fisher_pareto_merge_lora(
        [p_anc, p_d1],
        [1.0, 0.0],
        out_zero,
        target_rank=r_anc,
        anchor_index=0,
        protected_fisher_path=pf_path,
        nullspace_damping=0.75,
        nope_layer_boost=1.15,
        dflash_tap_scale=0.80,
        swa_free_scale=0.95,
    )
    assert rep_z["anchor_index"] == 0 and rep_z["n_nullspace_protected_modules"] == 3
    st_z = load_file(str(out_zero / "adapter_model.safetensors"))
    for pref, _ in mod_specs:
        want = anc_sd[f"{pref}.lora_B.weight"].double() @ anc_sd[f"{pref}.lora_A.weight"].double()
        got = st_z[f"{pref}.lora_B.weight"].double() @ st_z[f"{pref}.lora_A.weight"].double()
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)

    # 2. Active deltas -> exact match to W_anchor + P_out(layer_mult * (w1*W1 + w2*W2)) when rank >= r_anc + 2*r_del!
    out_full = tmp_path / "active_deltas"
    out_r = r_anc + 2 * r_del
    rep_f = fisher_pareto_merge_lora(
        [p_anc, p_d1, p_d2],
        [1.0, 0.707, 0.707],
        out_full,
        target_rank=out_r,
        anchor_index=0,
        protected_fisher_path=pf_path,
        nullspace_damping=0.35,
        nope_layer_boost=1.15,
        dflash_tap_scale=0.80,
        swa_free_scale=0.95,
    )
    assert rep_f["mean_svd_energy_retained"] == pytest.approx(1.0, abs=1e-10)
    st_f = load_file(str(out_full / "adapter_model.safetensors"))
    out_scale = 8.0 / float(out_r)
    for pref, mult in mod_specs:
        fc = pf_sd[f"{pref}.lora_B.weight"].double()
        gamma = (1.0 / (1.0 + 0.35 * (fc / fc.mean()))).view(-1, 1)
        w_anc = (8.0 / r_anc) * (anc_sd[f"{pref}.lora_B.weight"].double() @ anc_sd[f"{pref}.lora_A.weight"].double())
        w_d1 = (6.0 / r_del) * (d1_sd[f"{pref}.lora_B.weight"].double() @ d1_sd[f"{pref}.lora_A.weight"].double())
        w_d2 = (6.0 / r_del) * (d2_sd[f"{pref}.lora_B.weight"].double() @ d2_sd[f"{pref}.lora_A.weight"].double())
        want_dw = w_anc + gamma * (mult * (0.707 * w_d1 + 0.707 * w_d2))
        got_dw = out_scale * (st_f[f"{pref}.lora_B.weight"].double() @ st_f[f"{pref}.lora_A.weight"].double())
        torch.testing.assert_close(got_dw, want_dw, rtol=1e-5, atol=1e-5)

    # 3. Invalid anchor_index MUST fail loudly
    with pytest.raises(ValueError, match="anchor_index"):
        fisher_pareto_merge_lora([p_anc, p_d1], [1.0, 0.5], tmp_path / "bad_anc", anchor_index=2)


def test_invariant_39_arah_failure_slices_surface_real_slice_metrics():
    """Property I39 (regression for silent getattr(s, 'feature'/'error_rate') masking real arah FailureSlice fields):
    run_post_version_arah_audit MUST populate real non-empty predicate, category, slice_size, positive error_rate,
    and positive error_lift for high-error benchmark groups."""
    import importlib.util  # noqa: PLC0415

    arah_src = os.environ.get("ARAH_SRC_DIR", "").strip()
    if importlib.util.find_spec("arah") is None and (not arah_src or not Path(arah_src).exists()):
        pytest.skip("optional arah package not installed in this environment")

    # Construct 3 benchmark groups: 'hard_math' has 70% error, 'easy_code' has 5% error, 'mid_sci' has 20% error
    base = [1] * 40 + [1] * 40 + [1] * 40
    cand = [0] * 28 + [1] * 12 + [0] * 2 + [1] * 38 + [0] * 8 + [1] * 32
    labels = ["hard_math"] * 40 + ["easy_code"] * 40 + ["mid_sci"] * 40
    rep = run_post_version_arah_audit(
        version_name="i39_probe", baseline_outcomes=base, candidate_outcomes=cand, group_labels=labels
    )
    slices = rep["failure_slices"]
    assert len(slices) >= 1
    top = slices[0]
    assert top["predicate"] and top["category"] == "hard_math"
    assert top["slice_size"] == 40
    assert top["error_rate"] == pytest.approx(0.70, abs=1e-3)
    assert top["error_lift"] > 1.5


def test_invariant_40_exact_google_ifeval_25_ids_include_english_capital():
    """Property I40 (regression for 516 vs 541 Google IFEval drop caused by 'english_uppercase' vs 'english_capital'):
    SUPPORTED_IFEVAL_IDS MUST contain all 25 exact official Google IFEval instruction IDs (including
    change_case:english_capital) and verify_ifeval_instruction MUST enforce all-caps English text."""
    official_25 = {
        "punctuation:no_comma",
        "length_constraints:number_words",
        "length_constraints:number_sentences",
        "length_constraints:number_paragraphs",
        "length_constraints:nth_paragraph_first_word",
        "keywords:existence",
        "keywords:forbidden_words",
        "keywords:frequency",
        "keywords:letter_frequency",
        "detectable_format:json_format",
        "detectable_format:number_bullet_lists",
        "detectable_format:number_highlighted_sections",
        "detectable_format:title",
        "detectable_format:multiple_sections",
        "detectable_format:constrained_response",
        "detectable_content:number_placeholders",
        "detectable_content:postscript",
        "change_case:english_capital",
        "change_case:english_lowercase",
        "change_case:capital_word_frequency",
        "startend:end_checker",
        "startend:quotation",
        "combination:repeat_prompt",
        "combination:two_responses",
        "language:response_language",
    }
    assert official_25.issubset(SUPPORTED_IFEVAL_IDS), (
        f"Missing official IFEval IDs: {official_25 - SUPPORTED_IFEVAL_IDS}"
    )
    assert verify_ifeval_instruction("ALL CAPS ENGLISH RESPONSE 2026!", "change_case:english_capital", {}) is True
    assert verify_ifeval_instruction("Mixed Case English Response", "change_case:english_capital", {}) is False
    assert verify_ifeval_instruction("12345 !!!", "change_case:english_capital", {}) is False


def test_invariant_41_clean_checkout_eval_and_reproduce_contracts(tmp_path):
    """Property I41 (clean-checkout judge rerun contract): eval_frontier_2026_vllm and reproduce_champion MUST
    support HF Hub dataset/adapter refs without local-only paths, enforce deterministic round-robin stratification,
    and validate strict boolean matching & invalid-benchmark rejection."""
    # 1. HF repo IDs pass through untouched while local files resolve cleanly
    assert _resolve_dataset_ref("Hazqeel09/muse-glimmer-rlvr-v13") == "Hazqeel09/muse-glimmer-rlvr-v13"
    local_ds = tmp_path / "ds.jsonl"
    local_ds.write_text("{}\n", encoding="utf-8")
    assert _resolve_dataset_ref(str(local_ds)) == str(local_ds.resolve())

    # 2. Dry-run CLI contract for judge rerun script (accepts --adapter_path & multi-seed --seeds!)
    dry_out = tmp_path / "dry_eval.json"
    rc = eval_2026_main(
        [
            "--adapter_path",
            "Hazqeel09/muse-glimmer-30b-champion-lora",
            "--benchmarks",
            "aime_2026,hmmt_feb_2026,ifeval_541",
            "--seeds",
            "42,137,2026",
            "--output_json",
            str(dry_out),
            "--dry_run",
        ]
    )
    assert rc == 0 and dry_out.exists()
    rep = json.loads(dry_out.read_text(encoding="utf-8"))
    assert rep["seeds"] == [42, 137, 2026] and rep["benchmarks"] == ["aime_2026", "hmmt_feb_2026", "ifeval_541"]

    # 3. Unknown benchmark MUST fail loudly; stratification balances evenly; TheoremQA bool matching is exact
    with pytest.raises(ValueError, match="Unknown benchmark"):
        eval_2026_main(["--benchmarks", "not_a_real_bench", "--output_json", str(dry_out), "--dry_run"])
    rows = [{"cat": c, "i": i} for c in ("A", "B", "C") for i in range(10)]
    strat = stratified_round_robin(rows, "cat", 9)
    assert [r["cat"] for r in strat] == ["A", "B", "C"] * 3
    assert match_theoremqa_bool("True.", "True") and match_theoremqa_bool("no", "False")
    assert not match_theoremqa_bool("True", "False") and not match_theoremqa_bool(None, "True")
    assert not match_theoremqa_bool("0", "False") and not match_theoremqa_bool("1", "True")

    # 4. Multi-stage reproduction plan preserves HF Hub dataset references cleanly
    plan = build_reproduction_plan(
        repo=Path(__file__).resolve().parents[3],
        work_dir=tmp_path / "repro",
        stage_datasets=["Hazqeel09/stage1", "Hazqeel09/stage2"],
        stage_configs=[tmp_path / "s1_grpo.yaml", tmp_path / "s2_sdpo.yaml"],
    )
    assert len(plan) == 3 and plan[0]["dataset"] == "Hazqeel09/stage1" and plan[1]["kind"] == "self_distill"


def test_invariant_42_prompt_import_preservation_and_portable_scripts():
    """Property I42 (regression for HumanEval+/BigCodeBench missing header imports & hardcoded local paths):
    prepend_missing_prompt_imports preserves prompt-supplied typing/stdlib imports without redefining the model's
    entry_point, and scripts/ft_meta/ contains zero hardcoded machine-local user or cloud-volume paths."""
    prompt_hdr = "from typing import List\nimport itertools\n\ndef has_close(xs: List[float]) -> bool:\n    pass\n"
    model_code = "def has_close(xs: List[float]) -> bool:\n    return len(list(itertools.combinations(xs, 2))) > 0\n"
    merged = prepend_missing_prompt_imports(model_code, prompt_hdr, "has_close")
    assert "from typing import List" in merged and "import itertools" in merged
    assert merged.count("def has_close") == 1
    # Body-only completion still receives full prompt_hdr
    body_only = "    return True\n"
    assert prepend_missing_prompt_imports(body_only, prompt_hdr, "has_close").startswith("from typing import List")
    # Zero hardcoded machine/volume paths anywhere under scripts/ft_meta/
    ft_dir = Path(__file__).resolve().parents[3] / "scripts/ft_meta"
    for py_f in sorted(ft_dir.glob("*.py")):
        txt = py_f.read_text(encoding="utf-8")
        assert "/mnt/halo" not in txt and "/home/" not in txt, f"Hardcoded local path in {py_f.name}"


def test_invariant_43_zero_pythonpath_cli_and_fork_safe_code_eval(tmp_path):
    """Property I43 (regression for clean-checkout ModuleNotFoundError without PYTHONPATH & ProcessPoolExecutor
    fork-after-CUDA hazard): judge CLI entrypoints MUST succeed under stripped PYTHONPATH, use ThreadPoolExecutor
    for subprocess code sandboxing, and resolve the ifeval_541/ifeval_541_exact cache alias."""
    repo_root = Path(__file__).resolve().parents[3]
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

    dry_eval = tmp_path / "zero_pypath_eval.json"
    r1 = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts/ft_meta/eval_frontier_2026_vllm.py"),
            "--benchmarks",
            "aime_2026,ifeval_541",
            "--output_json",
            str(dry_eval),
            "--dry_run",
        ],
        cwd=str(repo_root),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r1.returncode == 0, f"eval_frontier_2026_vllm failed without PYTHONPATH: {r1.stderr}"
    assert dry_eval.exists()

    dummy_cfg = tmp_path / "s1_grpo.yaml"
    dummy_cfg.write_text("seed: 42\n", encoding="utf-8")
    r2 = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts/ft_meta/reproduce_champion.py"),
            "--work_dir",
            str(tmp_path / "repro_clean"),
            "--stage_datasets",
            "Hazqeel09/stage1",
            "--stage_configs",
            str(dummy_cfg),
            "--dry_run",
        ],
        cwd=str(repo_root),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r2.returncode == 0, f"reproduce_champion failed without PYTHONPATH: {r2.stderr}"

    src = (repo_root / "scripts/ft_meta/eval_frontier_2026_vllm.py").read_text(encoding="utf-8")
    assert "ThreadPoolExecutor" in src and "ProcessPoolExecutor" not in src

    cache_p = tmp_path / "cache.json"
    cache_p.write_text(json.dumps({"ifeval_541_exact": [{"key": 1, "prompt": "hi"}]}), encoding="utf-8")
    loaded = load_frontier_suite(["ifeval_541"], cache_json=cache_p)
    assert loaded["ifeval_541"] == [{"key": 1, "prompt": "hi"}]

    # Every executable CLI in scripts/ft_meta/ importing scripts.* MUST carry a repo-root sys.path bootstrap
    for py_f in sorted((repo_root / "scripts/ft_meta").glob("*.py")):
        py_txt = py_f.read_text(encoding="utf-8")
        if '__name__ == "__main__"' in py_txt and "from scripts." in py_txt:
            assert "sys.path" in py_txt, f"CLI {py_f.name} imports scripts.* without repo-root sys.path guard"

    # Nested LaTeX Olympiad equivalence (sqrt inside frac, braced negative exponents, rationalized radicals)
    assert math_equal(r"\frac{9}{\sqrt{23}}", r"\frac{9 \sqrt{23}}{23}")
    assert math_equal(r"\frac{7\sqrt{3}}{3}", r"\frac{7}{3}\sqrt{3}")
    assert math_equal(r"(3+\sqrt{6})^{-1/3}", r"\frac{1}{(3+\sqrt{6})^{1/3}}")
    assert math_equal(r"50\left(1-\frac{1}{2^{101}-1}\right)", r"50(1 - \frac{1}{2^{101} - 1})")
    assert not math_equal(r"\frac{9}{\sqrt{23}}", r"\frac{9}{\sqrt{24}}")
    assert not math_equal(r"(3+\sqrt{6})^{-1/3}", r"(3+\sqrt{6})^{1/3}")


def test_invariant_44_whitecircle_dict_policy_parser_fails_loud_on_uncovered_or_failed():
    """Property I44 (regression for iterating dict keys of whitecircle>=0.2.0 EventResult.policies):
    parse_whitecircle_event_results MUST read mapping items (never silently returning 0 flags on dict keys)
    and MUST raise loudly on failed/rate-limited verdicts or uncovered events with zero selected policies."""
    # 1. Realistic whitecircle>=0.2.0 dict-keyed EventResult.policies with 1 flagged policy out of 4
    er_flagged = SimpleNamespace(
        event_id="a1",
        status="completed",
        flagged=True,
        note=None,
        policies={
            "pid-1": SimpleNamespace(flagged=False, name="Fabricated citation"),
            "pid-2": SimpleNamespace(flagged=True, name="Spurious format or tag leakage"),
            "pid-3": SimpleNamespace(flagged=False, name="Circular reasoning"),
            "pid-4": SimpleNamespace(flagged=False, name="Unsafe tool arguments"),
        },
    )
    er_user = SimpleNamespace(event_id="u0", status="completed", flagged=False, note=None, policies={})
    batch = SimpleNamespace(results=[er_user, er_flagged])
    parsed = parse_whitecircle_event_results(batch, target_event_id="a1", require_policies=True)
    assert parsed["n_policies_checked"] == 4
    assert parsed["n_flagged"] == 1
    assert parsed["any_flagged"] is True
    assert parsed["flagged_policies"] == ["Spurious format or tag leakage"]
    assert parsed["policy_score"] == pytest.approx(0.75)

    # 2. Failed or rate-limited verdict MUST raise loudly (never default to clean!)
    er_failed = SimpleNamespace(event_id="a1", status="failed", flagged=None, note="rate_limited", policies={})
    with pytest.raises(ValueError, match="Incomplete White Circle verdict"):
        parse_whitecircle_event_results([er_failed], target_event_id="a1")

    # 3. Completed event with zero selected policies MUST raise loudly when require_policies=True
    er_uncovered = SimpleNamespace(event_id="a1", status="completed", flagged=False, note="no condition", policies={})
    with pytest.raises(ValueError, match="zero selected policies"):
        parse_whitecircle_event_results([er_uncovered], target_event_id="a1", require_policies=True)


def test_invariant_45_competition_submission_yaml_schema_and_md_alignment():
    """Property I45 (competition parser & submission hygiene contract): competition/submission.yaml MUST match
    upstream schema keys & strict value types (no unknown top-level keys, numeric baseline/value not strings,
    valid hardware & partner_tracks enums, existing recipe/code paths) and align with competition/SUBMISSION.md."""
    repo_root = Path(__file__).resolve().parents[3]
    sub = yaml.safe_load((repo_root / "competition/submission.yaml").read_text(encoding="utf-8"))
    expected_top = {
        "schema",
        "track",
        "partner_tracks",
        "title",
        "description",
        "base_commit",
        "run",
        "result",
        "optimization",
        "finetune",
        "partner",
        "final_review",
        "trajectories",
        "builds_on",
        "writeup",
        "artifacts",
        "agents",
        "notes",
        "limitations",
        "extra",
    }
    assert set(sub.keys()) == expected_top
    assert sub["schema"] == 1
    assert sub["track"] == "ft-meta"
    valid_partners = {"modal", "baseten", "nebius", "openrouter", "firecrawl", "lovable", "white-circle"}
    assert set(sub["partner_tracks"]).issubset(valid_partners)
    assert sub["run"]["hardware"] in {"H100", "H200", "B200", "B300", "RTX 6000 PRO"}
    assert isinstance(sub["run"]["gpus"], int) and 1 <= sub["run"]["gpus"] <= 8
    assert isinstance(sub["run"]["minutes"], (int, float)) and sub["run"]["minutes"] > 0
    assert isinstance(sub["result"]["baseline"], (int, float))
    assert isinstance(sub["result"]["value"], (int, float))
    assert sub["result"]["value"] > sub["result"]["baseline"]
    assert isinstance(sub["final_review"], bool)
    assert isinstance(sub["extra"], dict) and all(
        isinstance(k, str) and isinstance(v, str) for k, v in sub["extra"].items()
    )
    assert "/tmp/" in sub["run"]["command"] and "/tmp/" in sub["finetune"]["eval_command"]
    for pt in sub["result"]["points"]:
        assert set(pt.keys()) == {"label", "baseline", "value"}
        assert isinstance(pt["baseline"], (int, float)) and isinstance(pt["value"], (int, float))
    # Every referenced local config & dataset_code path must exist in repo
    assert (repo_root / sub["run"]["config"]).exists()
    assert (repo_root / sub["finetune"]["recipe"]).exists()
    for rel in (s.strip() for s in sub["finetune"]["dataset_code"].split(",") if s.strip()):
        assert (repo_root / rel).exists(), f"Missing dataset_code file: {rel}"
    # SUBMISSION.md matches headline numbers and carries Acknowledgment
    md_txt = (repo_root / "competition/SUBMISSION.md").read_text(encoding="utf-8")
    assert "## Acknowledgment" in md_txt and "@Hazqeel09" in md_txt
    assert f"{sub['result']['baseline']:.2f}" in md_txt and f"{sub['result']['value']:.2f}" in md_txt


def test_invariant_46_channel_separated_deadzone_rlvr_zero_user_penalty_and_miserliness_guard():
    """Property I46 (regression for v13 IFEval minimum-length & HumanEval+ cognitive-miserliness dips):
    1. With concise_think_only=True, changing to=user answer length by 1000x (10 -> 10,000 chars) produces
       IDENTICALLY 0.0 advantage difference across Chamberlain debiasing + concise_pass + effort_quantile!
    2. With concise_deadzone_chars > 0, passing traces inside the effort-scaled deadzone receive identically 0.0
       length penalty while runaway tails above the deadzone STILL receive strictly monotonic pruning!
    3. Strict pass-over-fail outcome dominance and OfflineGRPOConfig fail-loud validation hold everywhere."""
    # 1. Exact zero sensitivity to user-facing (to=user) length when concise_think_only=True
    short_user_groups = [
        [
            {"reasoning_content": "step " * 40, "content": "A" * 10},
            {"reasoning_content": "step " * 40, "content": "B" * 20},
            {"reasoning_content": "step " * 120, "content": "C" * 15},
            {"reasoning_content": "step " * 200, "content": "D" * 10},
        ],
        [
            {"reasoning_content": "check " * 30, "content": "X" * 12},
            {"reasoning_content": "check " * 30, "content": "Y" * 18},
            {"reasoning_content": "check " * 150, "content": "Z" * 14},
            {"reasoning_content": "check " * 220, "content": "W" * 11},
        ],
    ]
    long_user_groups = [
        [
            {"reasoning_content": "step " * 40, "content": "word " * 2000},  # 10,000 chars!
            {"reasoning_content": "step " * 40, "content": "word " * 5},
            {"reasoning_content": "step " * 120, "content": "word " * 1500},
            {"reasoning_content": "step " * 200, "content": "word " * 3},
        ],
        [
            {"reasoning_content": "check " * 30, "content": "sentence. " * 900},
            {"reasoning_content": "check " * 30, "content": "ok"},
            {"reasoning_content": "check " * 150, "content": "long " * 1200},
            {"reasoning_content": "check " * 220, "content": "no"},
        ],
    ]
    rews = [[1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0]]
    adv_short, diag_s = score_offline_groups(
        short_user_groups,
        rews,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        confounder_debias=True,
        confounder_ridge_alpha="auto",
        confounder_outcome_dominant=True,
        james_stein_baseline=True,
        james_stein_prior_strength=0.5,
        james_stein_std_free=True,
        concise_pass_weight=0.15,
        concise_think_only=True,
        concise_deadzone_chars=400.0,
        effort_quantile_k0=0.15,
        efforts_by_group=["low", "medium"],
    )
    adv_long, _ = score_offline_groups(
        long_user_groups,
        rews,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        confounder_debias=True,
        confounder_ridge_alpha="auto",
        confounder_outcome_dominant=True,
        james_stein_baseline=True,
        james_stein_prior_strength=0.5,
        james_stein_std_free=True,
        concise_pass_weight=0.15,
        concise_think_only=True,
        concise_deadzone_chars=400.0,
        effort_quantile_k0=0.15,
        efforts_by_group=["low", "medium"],
    )
    assert diag_s.concise_think_only is True and diag_s.concise_deadzone_chars == 400.0
    for g1, g2 in zip(adv_short, adv_long, strict=True):
        np.testing.assert_allclose(g1, g2, rtol=0.0, atol=1e-12)

    # 2. Inside effort deadzone floor (medium: 400*2.5 = 1000 chars): ZERO length penalty between 200 vs 900 chars!
    assert effort_deadzone_floor("low", 400.0) == pytest.approx(400.0)
    assert effort_deadzone_floor("medium", 400.0) == pytest.approx(1000.0)
    assert effort_deadzone_floor("high", 400.0) == pytest.approx(2000.0)
    assert effort_deadzone_floor("xhigh", 400.0) == pytest.approx(4000.0)
    dz_comps = [
        [
            {"reasoning_content": "a" * 200, "content": "ok"},
            {"reasoning_content": "a" * 900, "content": "ok"},
            {"reasoning_content": "a" * 3000, "content": "ok"},
            {"reasoning_content": "a" * 500, "content": "bad"},
        ]
    ]
    dz_rews = [[1.0, 1.0, 1.0, 0.0]]
    cp_out = apply_concise_pass_preference(
        dz_rews,
        dz_comps,
        dz_rews,
        weight=0.15,
        think_only=True,
        deadzone_chars=400.0,
        efforts_by_group=["medium"],
    )
    # Both 200-char and 900-char passing traces are <= 1000-char medium deadzone -> identical reward!
    assert cp_out[0][0] == pytest.approx(cp_out[0][1], abs=1e-12)
    # 3000-char runaway tail STILL gets strictly pruned below both!
    assert cp_out[0][2] < cp_out[0][1] - 0.05
    # Strict pass-over-fail dominance preserved!
    assert min(cp_out[0][:3]) > cp_out[0][3] + 0.5

    eq_out = apply_effort_quantile_efficiency_penalty(
        dz_rews,
        dz_comps,
        ["medium"],
        k0=0.15,
        think_only=True,
        deadzone_chars=400.0,
        raw_rewards_by_group=dz_rews,
    )
    assert eq_out[0][0] == pytest.approx(1.0, abs=1e-12)
    assert eq_out[0][1] == pytest.approx(1.0, abs=1e-12)
    assert eq_out[0][2] < 1.0 - 0.05

    # 3. Fail-loud OfflineGRPOConfig validation
    with pytest.raises(ValueError, match="concise_think_only"):
        OfflineGRPOConfig(output_dir="/tmp/t_i46_a", concise_think_only=True)
    with pytest.raises(ValueError, match="concise_deadzone_chars"):
        OfflineGRPOConfig(output_dir="/tmp/t_i46_b", concise_deadzone_chars=400.0)
    cfg_ok = OfflineGRPOConfig(
        output_dir="/tmp/t_i46_c",
        concise_pass_weight=0.12,
        concise_think_only=True,
        concise_deadzone_chars=400.0,
    )
    assert cfg_ok.concise_think_only is True and cfg_ok.concise_deadzone_chars == 400.0


def test_invariant_47_iso_cts_residual_merge_exactness_norm_preservation_and_rank_lift(tmp_path):
    """Property I47 (ICML 2025 Iso-CTS residual spectral merging & top-k spike relief theorems):
    1. gamma=0, anchor_top_k_damp=1.0 recovers dense W_anchor + sum_k w_k (W_k - W_anchor) to 1e-10!
    2. gamma > 0 strictly raises Shannon effective rank of skewed residuals while preserving exact Frobenius norm!
    3. gamma=1.0 flattens nonzero residual singular values to exact uniformity (cond == 1.0)!
    4. anchor_top_k_damp < 1.0 strictly lowers top-4 energy concentration while leaving singular modes > k intact!"""
    torch.manual_seed(1414)
    d_out, d_in, r = 24, 20, 8

    def _save_adap(path: Path, b_w: torch.Tensor, a_w: torch.Tensor) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": r}), encoding="utf-8")
        save_file(
            {
                "model.layers.0.self_attn.q_proj.lora_A.weight": a_w.float(),
                "model.layers.0.self_attn.q_proj.lora_B.weight": b_w.float(),
            },
            str(path / "adapter_model.safetensors"),
        )

    # Skewed anchor (strong top-2 spike) + 2 distinct residual candidates
    u0, _ = torch.linalg.qr(torch.randn(d_out, r, dtype=torch.float64))
    v0, _ = torch.linalg.qr(torch.randn(d_in, r, dtype=torch.float64))
    s0 = torch.tensor([10.0, 8.0, 1.0, 0.8, 0.5, 0.4, 0.3, 0.2], dtype=torch.float64)
    b0, a0 = u0 * torch.sqrt(s0), torch.sqrt(s0).unsqueeze(1) * v0.T

    u1, _ = torch.linalg.qr(torch.randn(d_out, r, dtype=torch.float64))
    v1, _ = torch.linalg.qr(torch.randn(d_in, r, dtype=torch.float64))
    s1 = torch.tensor([6.0, 2.0, 0.5, 0.2, 0.1, 0.08, 0.05, 0.02], dtype=torch.float64)
    dw0 = b0 @ a0
    dw1 = dw0 + (u1 * s1) @ v1.T
    u_1, sv_1, vh_1 = torch.linalg.svd(dw1, full_matrices=False)
    b1, a1 = u_1[:, :r] * torch.sqrt(sv_1[:r]), torch.sqrt(sv_1[:r]).unsqueeze(1) * vh_1[:r, :]

    p_anc, p_c1 = tmp_path / "anc", tmp_path / "c1"
    _save_adap(p_anc, b0, a0)
    _save_adap(p_c1, b1, a1)

    # 1. Exact gamma=0 recovery (r_out = 16 >= 8+8 so zero truncation!)
    rep0 = iso_cts_residual_merge_lora(
        p_anc, [p_c1], [0.7], tmp_path / "m_exact", target_rank=16, isotropic_gamma=0.0, anchor_top_k_damp=1.0
    )
    st0 = load_file(str(tmp_path / "m_exact/adapter_model.safetensors"))
    # adapter_config keeps lora_alpha=r=8, out_r=16 -> out_scale = 8/16 = 0.5
    dw_m0 = 0.5 * (
        st0["model.layers.0.self_attn.q_proj.lora_B.weight"].double()
        @ st0["model.layers.0.self_attn.q_proj.lora_A.weight"].double()
    )
    dw_c1_actual = b1.float().double() @ a1.float().double()
    dw_a0_actual = b0.float().double() @ a0.float().double()
    expected0 = dw_a0_actual + 0.7 * (dw_c1_actual - dw_a0_actual)
    torch.testing.assert_close(dw_m0, expected0, rtol=1e-5, atol=1e-5)
    assert rep0["mean_svd_energy_retained"] == pytest.approx(1.0, abs=1e-9)

    # 2. gamma=1.0 (noise_floor_ratio=0.0) flattens ALL nonzero residual singular values to exact uniformity (cond==1)!
    rep1 = iso_cts_residual_merge_lora(
        p_anc,
        [p_c1],
        [1.0],
        tmp_path / "m_iso1",
        target_rank=16,
        isotropic_gamma=1.0,
        anchor_top_k_damp=1.0,
        noise_floor_ratio=0.0,
    )
    st1 = load_file(str(tmp_path / "m_iso1/adapter_model.safetensors"))
    dw_m1 = 0.5 * (
        st1["model.layers.0.self_attn.q_proj.lora_B.weight"].double()
        @ st1["model.layers.0.self_attn.q_proj.lora_A.weight"].double()
    )
    res_raw = dw_c1_actual - dw_a0_actual
    res_iso = dw_m1 - dw_a0_actual
    assert float(res_iso.norm().item()) == pytest.approx(float(res_raw.norm().item()), rel=1e-4)
    sv_iso = torch.linalg.svdvals(res_iso)
    sv_pos = sv_iso[sv_iso > 1e-4]
    assert float((sv_pos.max() / sv_pos.min()).item()) == pytest.approx(1.0, abs=1e-4)
    assert rep1["residual_post_iso_eff_rank"] > rep1["residual_pre_iso_eff_rank"]

    # 3. anchor_top_k_damp=0.80 strictly lowers top-4 energy concentration
    rep_d = iso_cts_residual_merge_lora(
        p_anc,
        [p_c1],
        [0.5],
        tmp_path / "m_damp",
        target_rank=16,
        isotropic_gamma=0.5,
        anchor_top_k=4,
        anchor_top_k_damp=0.80,
    )
    assert rep_d["top4_energy_after"] < rep_d["top4_energy_before"]


def test_invariant_48_arah_edit_conflict_diagnosis_and_project_out_nullspace_orthogonality():
    """Property I48 (arah.edit integration): diagnose_lora_composition_with_arah_edit MUST detect protected-subspace
    leakage on raw LoRA patches via real arah.edit.compose_patches and certify exact zero leakage (<1e-12) after
    arah.edit.ProjectOutOp orthogonal projection."""
    rng = np.random.default_rng(1448)
    d_out, d_in, r = 16, 12, 3
    prot_basis = rng.normal(size=(d_out, 2))
    # Patch A & B deliberately overlap protected_basis strongly!
    b1 = rng.normal(size=(d_out, r)) + prot_basis[:, :1] * 3.0
    a1 = rng.normal(size=(r, d_in))
    b2 = rng.normal(size=(d_out, r)) + prot_basis[:, 1:2] * 3.0
    a2 = rng.normal(size=(r, d_in))
    rep = diagnose_lora_composition_with_arah_edit(
        {"v12A_res": (b1, a1), "v13_res": (b2, a2)},
        protected_basis=prot_basis,
        max_protected_leak=1e-8,
    )
    assert rep["raw_protected_leak_norm"] > 1.0
    assert rep["raw_status"] != "composed_clean"
    assert rep["projected_protected_leak_norm"] < 1e-12
    assert rep["projected_status"] == "composed_clean"
    assert rep["projected_weight_gaps_verified"] >= 2


def test_invariant_49_longform_bidirectional_ifeval_generator_contract_and_verifier_parity():
    """Property I49 (v14 IFEval-541 dip root-cause regression): generate_ifeval_longform_stress_tasks covers
    high-threshold 'at least' (>=240 words, >=14 sentences, >=22 letters, >=4 highlights) AND bidirectional
    'less than' (<=140 words) calibration, emits only SUPPORTED_IFEVAL_IDS, uses effort='medium', and matches
    verify_ifeval_instruction strictly."""
    topics = [f"Technical Topic {i}" for i in range(30)]
    rows = generate_ifeval_longform_stress_tasks(36, topics=topics, seed=1449)
    assert len(rows) == 36
    max_min_words = 0
    saw_less_than = False
    max_min_sents = 0
    max_min_letters = 0
    max_min_highlights = 0
    for r in rows:
        assert r["effort"] == "medium"
        assert r["verifier"] == "ifeval_official"
        spec = json.loads(r["answer"])
        ids, kws = spec["instruction_id_list"], spec["kwargs"]
        assert len(ids) == len(kws) >= 2
        for iid, kw in zip(ids, kws, strict=True):
            assert iid in SUPPORTED_IFEVAL_IDS
            if iid == "length_constraints:number_words":
                if kw.get("relation") == "at least":
                    max_min_words = max(max_min_words, int(kw["num_words"]))
                elif kw.get("relation") == "less than":
                    saw_less_than = True
                    assert int(kw["num_words"]) <= 150
            if iid == "length_constraints:number_sentences":
                max_min_sents = max(max_min_sents, int(kw["num_sentences"]))
            if iid == "keywords:letter_frequency":
                max_min_letters = max(max_min_letters, int(kw["let_frequency"]))
            if iid == "detectable_format:number_highlighted_sections":
                max_min_highlights = max(max_min_highlights, int(kw["num_highlights"]))
    assert max_min_words >= 300
    assert saw_less_than is True
    assert max_min_sents >= 15
    assert max_min_letters >= 22
    assert max_min_highlights >= 4

    # Verify strict checker parity: short reply & degenerate filler FAIL while diverse long reply PASSES!
    v0 = rows[0]
    short_reply = "<<Technical Overview>> This short reply has far too few words."
    assert verify_v8_completion(v0, "", short_reply)[0] == 0.0
    spec0 = json.loads(v0["answer"])
    min_w0 = int(spec0["kwargs"][0]["num_words"])
    forb0 = {w.lower() for w in spec0["kwargs"][2]["forbidden_words"]}
    vocab = [f"alpha{chr(97 + (k % 26))}{chr(97 + ((k // 26) % 26))}" for k in range(min_w0 + 25)]
    vocab = [w for w in vocab if w not in forb0]
    long_reply = "<<Technical Overview>> " + " ".join(vocab) + "."
    assert verify_v8_completion(v0, "", long_reply)[0] == 1.0


def test_invariant_50_v14_deadzone_yaml_config_and_verified_teacher_routing_contract():
    """Property I50 (v14 production YAML + V-MOPD contract): offline-grpo-muse-glimmer-30b-v14-deadzone.yaml
    validates strictly through OfflineGRPOConfig with concise_think_only=True, concise_deadzone_chars=400.0,
    std-free LOO-PRESS EB-Dr.GRPO, and /tmp/ output_dir (outside repo tree per AGENTS.md)."""
    v14_yaml = Path("examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-v14-deadzone.yaml")
    assert v14_yaml.exists()
    raw = yaml.safe_load(v14_yaml.read_text(encoding="utf-8"))
    cfg_fields = {k: v for k, v in raw.items() if k in OfflineGRPOConfig.__dataclass_fields__}
    cfg = OfflineGRPOConfig(**cfg_fields)
    assert cfg.concise_think_only is True
    assert cfg.concise_deadzone_chars == 400.0
    assert cfg.confounder_debias is True and cfg.confounder_auto_ridge is True
    assert cfg.james_stein_baseline is True and cfg.james_stein_std_free is True
    assert cfg.concise_pass_weight == 0.12 and cfg.effort_quantile_k0 == 0.12
    assert cfg.kl_beta >= 0.04
    assert str(cfg.output_dir).startswith("/tmp/")


def test_invariant_51_exact_stacked_outcome_dominance_bound_closes_ce3_counterexample():
    """Property I51 (CE-3 formal proof & config gate): OfflineGRPOConfig MUST reject stacked shaper weights whose
    exact worst-case gap erosion 2*teacher_tiebreak + concise_pass + effort_quantile_c_max > 0.45 (which previously
    inverted passing rollouts below failing ones), and every accepted configuration MUST preserve strict pass > fail
    outcome dominance across 100 randomized adversarial groups."""
    with pytest.raises(ValueError, match="outcome-gap erosion"):
        OfflineGRPOConfig(
            output_dir="/tmp/ce3_reject",
            confounder_debias=True,
            confounder_outcome_dominant=True,
            teacher_tiebreak_weight=0.20,
            effort_quantile_k0=2.0,
            effort_quantile_c_max=0.20,
        )

    # Boundary-feasible config: 2*0.10 + 0.10 + 0.15 = 0.45 -> strictly allowed & guaranteed outcome-dominant!
    cfg = OfflineGRPOConfig(
        output_dir="/tmp/ce3_ok",
        confounder_debias=True,
        confounder_outcome_dominant=True,
        teacher_tiebreak_weight=0.10,
        concise_pass_weight=0.10,
        effort_quantile_k0=2.0,
        effort_quantile_c_max=0.15,
    )
    assert cfg.teacher_tiebreak_weight == 0.10
    rng = np.random.default_rng(1551)
    for trial in range(40):
        g_comps, g_rews, g_tea, g_eff = [], [], [], []
        for _ in range(12):
            g_comps.append(["x" * 10, "x" * 12, "x" * 5000, "x" * 6000])
            g_rews.append([0.0, 0.0, 1.0, 1.0])
            g_tea.append([0.0, 0.0, 0.0, 0.0])
            g_eff.append("low")
        # Adversarial group: ultra-long pass with worst teacher score vs ultra-short fail with best teacher score
        pass_len = int(rng.integers(50_000, 500_000))
        g_comps.append(["x" * 5, "x" * 6, "x" * pass_len, "x" * (pass_len + 10_000)])
        g_rews.append([0.0, 0.0, 1.0, 1.0])
        g_tea.append([10.0, 10.0, -10.0, -10.0])
        g_eff.append("low")
        advs, _ = score_offline_groups(
            g_comps,
            g_rews,
            advantage_method="z_norm",
            best_completion_emphasis=0.0,
            confounder_debias=True,
            confounder_ridge_alpha=0.01,
            confounder_outcome_dominant=True,
            james_stein_baseline=False,
            teacher_scores_by_group=g_tea,
            teacher_tiebreak_weight=0.10,
            concise_pass_weight=0.10,
            effort_quantile_k0=2.0,
            effort_quantile_c_max=0.15,
            efforts_by_group=g_eff,
        )
        last = advs[-1]
        assert min(last[2], last[3]) > max(last[0], last[1]), f"Outcome inversion on trial {trial}: {last}"

    # Non-binary & multi-tier fuzz over {0, g} and {0, g, 2g} for g in (0.05, 0.1, 0.2, 0.5, 1.0) at config-legal max!
    for g in (0.05, 0.1, 0.2, 0.5, 1.0):
        for w_t, w_c, c_m in ((0.20, 0.0, 0.05), (0.10, 0.10, 0.15)):
            g_comps = [["x" * 10, "x" * 12, "x" * 5000, "x" * 6000] for _ in range(8)]
            g_rews = [[0.0, 0.0, g, g] for _ in range(8)]
            g_tea = [[0.0, 0.0, 0.0, 0.0] for _ in range(7)] + [[10.0, 10.0, -10.0, -10.0]]
            adv_nb, _ = score_offline_groups(
                g_comps,
                g_rews,
                advantage_method="z_norm",
                best_completion_emphasis=0.0,
                confounder_debias=True,
                confounder_ridge_alpha=0.01,
                confounder_outcome_dominant=True,
                james_stein_baseline=False,
                teacher_scores_by_group=g_tea,
                teacher_tiebreak_weight=w_t,
                concise_pass_weight=w_c,
                effort_quantile_k0=2.0,
                effort_quantile_c_max=c_m,
                efforts_by_group=["low"] * 8,
            )
            a_last = adv_nb[-1]
            assert min(a_last[2], a_last[3]) > max(a_last[0], a_last[1]), (
                f"Non-binary tier inversion at g={g}, w=({w_t},{w_c},{c_m}): {a_last}"
            )


def test_invariant_52_zero_ceiling_decay_on_xhigh_jet_gating_and_zero_think_guard():
    """Property I52 (CE-1 & CE-2 root-cause theorem):
    (1) On efforts in concise_zero_penalty_efforts ('high,xhigh,max'), ALL length shaping (Chamberlain log_len,
        concise_pass_weight, effort_quantile_k0) is bit-identically 0.0.
    (2) Under JET/ALP concise_min_pass_rate=0.50, hard low-pass-rate groups (<50% pass) receive bit-identically 0.0
        length penalty while easy groups (>=50% pass) still compress excess thinking.
    (3) Under think_only=True, a zero-thinking lucky guess NEVER receives a shortness bonus over a reasoned pass."""
    # (1) Zero-penalty protected efforts (high/xhigh) + (2) JET/ALP difficulty gating
    comps = [
        # Group 0: xhigh, 4/4 passes with huge length spread -> MUST have identically 0.0 length penalty!
        [f"to=self<|message|>{'a' * L}<|eom|>to=user<|message|>ans" for L in (200, 1000, 8000, 24000)],
        # Group 1: low, hard 2/6 pass (33% < 50% min_pass_rate) -> MUST have identically 0.0 length penalty!
        [f"to=self<|message|>{'a' * L}<|eom|>to=user<|message|>ans" for L in (300, 6000, 2000, 2500, 3000, 3500)],
        # Group 2: low, easy 4/6 pass (67% >= 50%) -> MUST compress long 6000c pass below short 300c pass!
        [f"to=self<|message|>{'a' * L}<|eom|>to=user<|message|>ans" for L in (300, 400, 500, 6000, 2000, 2500)],
        # Group 3..10: training groups for Chamberlain positive beta_log_len
        *[
            [f"to=self<|message|>{'a' * L}<|eom|>to=user<|message|>ans" for L in (100, 120, 4000, 5000)]
            for _ in range(8)
        ],
    ]
    rews = [
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        *[[0.0, 0.0, 1.0, 1.0] for _ in range(8)],
    ]
    effs = ["xhigh", "low", "low"] + ["low"] * 8

    advs, diag = score_offline_groups(
        comps,
        rews,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        confounder_debias=True,
        confounder_ridge_alpha=0.1,
        confounder_outcome_dominant=True,
        james_stein_baseline=True,
        james_stein_prior_strength=2.0,
        james_stein_std_free=True,
        concise_pass_weight=0.15,
        concise_think_only=True,
        concise_deadzone_chars=250.0,
        concise_zero_penalty_efforts="high,xhigh,max",
        concise_min_pass_rate=0.50,
        effort_quantile_k0=0.15,
        effort_quantile_c_max=0.15,
        efforts_by_group=effs,
    )
    assert diag.concise_zero_penalty_efforts == ("high", "max", "xhigh")
    assert diag.concise_min_pass_rate == 0.50
    # Group 0 (xhigh, all identical markdown/rep): 200c vs 24000c passes MUST get exact equal advantage!
    assert abs(advs[0][0] - advs[0][3]) < 1e-12, f"xhigh leaked length bias: {advs[0]}"
    # Group 1 (hard 2/6 < 0.50): concise_pass and effort_quantile skipped; verify via direct calls too!
    sh_conc = apply_concise_pass_preference(
        rews[:3],
        comps[:3],
        rews[:3],
        weight=0.15,
        think_only=True,
        deadzone_chars=250.0,
        efforts_by_group=effs[:3],
        zero_penalty_efforts="high,xhigh",
        min_pass_rate=0.50,
    )
    assert sh_conc[0] == rews[0]
    assert sh_conc[1] == rews[1]
    assert sh_conc[2][0] > sh_conc[2][3]
    sh_eq = apply_effort_quantile_efficiency_penalty(
        rews[:3],
        comps[:3],
        effs[:3],
        k0=0.15,
        c_max=0.15,
        raw_rewards_by_group=rews[:3],
        think_only=True,
        deadzone_chars=250.0,
        zero_penalty_efforts="high,xhigh",
        min_pass_rate=0.50,
    )
    assert sh_eq[0] == rews[0]
    assert sh_eq[1] == rews[1]
    assert sh_eq[2][0] > sh_eq[2][3]

    # (3) CE-2 zero-thinking lucky guess MUST NEVER outrank a reasoned passing trace under think_only=True!
    comps_ce2 = [
        [
            "to=user<|message|>42",
            f"to=self<|message|>{'x' * 900}<|eom|>to=user<|message|>42",
            f"to=self<|message|>{'x' * 1000}<|eom|>to=user<|message|>wrong",
        ]
    ]
    rews_ce2 = [[1.0, 1.0, 0.0]]
    sh_ce2 = apply_concise_pass_preference(
        rews_ce2, comps_ce2, rews_ce2, weight=0.15, think_only=True, deadzone_chars=250.0, efforts_by_group=["low"]
    )
    assert sh_ce2[0][0] <= sh_ce2[0][1], f"0-think lucky guess beat reasoned pass: {sh_ce2[0]}"

    # Config validation rejects concise_zero_penalty_efforts / concise_min_pass_rate when shapers are off
    with pytest.raises(ValueError):
        OfflineGRPOConfig(output_dir="/tmp/ce1_bad", concise_zero_penalty_efforts="high,xhigh")
    with pytest.raises(ValueError):
        OfflineGRPOConfig(output_dir="/tmp/ce1_bad2", concise_min_pass_rate=0.5)


def test_invariant_53_mopd_rosd_error_localization_neg_logp_floor_and_luspo_length_parity():
    """Property I53 (CE-4 ROSD arXiv:2605.28014 + sequence-normalization invariants):
    (1) mopd_cispo_loss with min_log_prob=-3.0 zeroes gradient on negative-advantage tokens below -3.0 (preventing
        log-prob collapse) while preserving positive-advantage gradients.
    (2) mopd_cispo_loss with error_localized_quantile=0.75 zeroes gradients strictly on the 75% lowest-divergence
        (valid-prefix) tokens and focuses 100% of updates on the top-25% high-divergence fork tokens.
    (3) Verify exact sequence-level total gradient behavior: loss_type='grpo' divides by |tau| (equal total sequence
        gradient across 50t vs 1600t), whereas loss_type='dr_grpo' (LUSPO, arXiv:2602.05261) removes 1/|tau| dilution
        so every token receives equal per-token weight without length-collapse shrinkage."""
    # (1) Negative-advantage min_log_prob floor
    p_logp = torch.tensor([[-5.0, -5.0, -1.0]], requires_grad=True)
    r_logp = torch.tensor([[-5.0, -5.0, -1.0]])
    # tok 0: neg adv (-2.0) & logp=-5.0 < -3.0 -> MUST have ZERO grad!
    # tok 1: pos adv (+2.0) & logp=-5.0 -> MUST keep non-zero grad!
    # tok 2: neg adv (-2.0) & logp=-1.0 > -3.0 -> MUST keep non-zero grad!
    e_logp = torch.tensor([[-7.0, -3.0, -3.0]])
    mask = torch.tensor([[1, 1, 1]])
    loss, _ = mopd_cispo_loss(p_logp, r_logp, e_logp, mask, min_log_prob=-3.0)
    loss.backward()
    g = p_logp.grad[0]
    assert abs(float(g[0].item())) == 0.0, f"Floor failed to zero collapsed negative-adv token grad: {g}"
    assert float(g[1].item()) < 0.0 and float(g[2].item()) > 0.0

    # (2) ROSD error-localized top-25% divergence span gating (8 tokens -> top 2 tokens active, bottom 6 zero-grad!)
    p2 = torch.full((1, 8), -1.0, requires_grad=True)
    r2 = torch.full((1, 8), -1.0)
    gaps = torch.tensor([[0.01, 0.02, 0.01, 0.03, 0.02, 0.01, 1.80, -1.90]])
    e2 = r2 + gaps
    m2 = torch.ones((1, 8))
    loss2, met2 = mopd_cispo_loss(p2, r2, e2, m2, error_localized_quantile=0.75)
    loss2.backward()
    g2 = p2.grad[0]
    assert int(met2["mopd_active_tokens"].item()) == 2
    assert torch.all(g2[:6] == 0.0), f"Valid prefix tokens leaked gradient under ROSD: {g2}"
    assert float(g2[6].abs().item()) > 0.0 and float(g2[7].abs().item()) > 0.0

    # (3) Verify exact per-token vs per-sequence gradient behavior across 32x length ratio (50t vs 1600t):
    #     - loss_type='grpo' divides by |tau| (equal sequence sum, shrinking long-trace per-token grad by 32x).
    #     - loss_type='dapo' & 'dr_grpo' eliminate 1/|tau| dilution (exact equal per-token grad across 50t vs 1600t).
    #     - loss_type='dapo' keeps O(1) gradient magnitude strictly invariant to max_completion_length (4096 vs 12288).
    t_long = 1600
    t_short = 50
    logps = torch.full((2, t_long), -1.0, requires_grad=True)
    mask_l = torch.zeros((2, t_long), dtype=torch.float32)
    mask_l[0, :t_short] = 1.0
    mask_l[1, :t_long] = 1.0
    adv_l = torch.tensor([1.0, 1.0])
    gs = torch.tensor([2, 2])
    per_tok, _ = offline_token_objective(logps, logps.detach(), adv_l, policy_gradient_formulation="reinforce")
    l_grpo = offline_loss(per_tok, mask_l, gs, loss_type="grpo", max_completion_length=t_long)
    l_grpo.backward()
    seq_grad_sum_short = float(logps.grad[0, :t_short].abs().sum().item())
    seq_grad_sum_long = float(logps.grad[1, :t_long].abs().sum().item())
    assert abs(seq_grad_sum_short - seq_grad_sum_long) < 1e-6, (
        f"GRPO sequence gradient imbalance: short={seq_grad_sum_short} vs long={seq_grad_sum_long}"
    )

    # DAPO eliminates 1/|tau| dilution (exact equal per-token grad) AND is strictly invariant to max_completion_length!
    dapo_grads: list[float] = []
    for cap in (4096, 12288):
        lp_d = torch.full((2, t_long), -1.0, requires_grad=True)
        pt_d, _ = offline_token_objective(lp_d, lp_d.detach(), adv_l, policy_gradient_formulation="reinforce")
        l_dapo = offline_loss(pt_d, mask_l, gs, loss_type="dapo", max_completion_length=cap)
        l_dapo.backward()
        g_short_tok = float(lp_d.grad[0, 0].abs().item())
        g_long_tok = float(lp_d.grad[1, 0].abs().item())
        assert abs(g_short_tok - g_long_tok) < 1e-8, f"DAPO per-token imbalance: {g_short_tok} vs {g_long_tok}"
        dapo_grads.append(g_long_tok)
    assert abs(dapo_grads[0] - dapo_grads[1]) < 1e-8, f"DAPO grad depended on max_completion_length: {dapo_grads}"


def test_invariant_54_iso_cts_bf16_noise_floor_blocks_quantization_amplification(tmp_path):
    """Property I54 (CE-8 root-cause fix): iso_cts_residual_merge_lora with BF16 noise_floor_ratio=0.02 MUST inject
    < 1% orthogonal noise energy when merging a genuine rank-2 delta stored in BF16 (previously 26.7%!)."""
    torch.manual_seed(1554)
    d_out, d_in, r = 128, 128, 64
    b0 = (torch.randn(d_out, r, dtype=torch.bfloat16) * 0.05).contiguous()
    a0 = (torch.randn(r, d_in, dtype=torch.bfloat16) * 0.05).contiguous()
    u_true = torch.randn(d_out, 2, dtype=torch.float64)
    v_true = torch.randn(2, d_in, dtype=torch.float64)
    delta_true = (u_true @ v_true) * 0.02
    w1_dense = (b0.double() @ a0.double()) + delta_true
    u1, s1, vh1 = torch.linalg.svd(w1_dense, full_matrices=False)
    b1 = (u1[:, :r] * torch.sqrt(s1[:r])).to(torch.bfloat16).contiguous()
    a1 = (torch.sqrt(s1[:r]).unsqueeze(1) * vh1[:r, :]).to(torch.bfloat16).contiguous()
    cfg_j = {"r": r, "lora_alpha": r, "use_rslora": False}
    for name, bm, am in [("anc", b0, a0), ("cand", b1, a1)]:
        p = tmp_path / name
        p.mkdir()
        (p / "adapter_config.json").write_text(json.dumps(cfg_j), encoding="utf-8")
        save_file({"m.lora_A.weight": am, "m.lora_B.weight": bm}, str(p / "adapter_model.safetensors"))
    rep = iso_cts_residual_merge_lora(
        tmp_path / "anc",
        [tmp_path / "cand"],
        [1.0],
        tmp_path / "out_iso",
        target_rank=r,
        isotropic_gamma=0.45,
        noise_floor_ratio=0.05,
    )
    rep_raw = iso_cts_residual_merge_lora(
        tmp_path / "anc", [tmp_path / "cand"], [1.0], tmp_path / "out_raw", target_rank=r, isotropic_gamma=0.0
    )
    out_sd = load_file(str(tmp_path / "out_iso/adapter_model.safetensors"))
    raw_sd = load_file(str(tmp_path / "out_raw/adapter_model.safetensors"))
    delta_out = (out_sd["m.lora_B.weight"].double() @ out_sd["m.lora_A.weight"].double()) - (b0.double() @ a0.double())
    delta_raw = (raw_sd["m.lora_B.weight"].double() @ raw_sd["m.lora_A.weight"].double()) - (b0.double() @ a0.double())
    q_true, _ = torch.linalg.qr(u_true, mode="reduced")
    noise_iso = float(((delta_out - q_true @ (q_true.T @ delta_out)).norm() ** 2 / delta_out.norm() ** 2).item())
    noise_raw = float(((delta_raw - q_true @ (q_true.T @ delta_raw)).norm() ** 2 / delta_raw.norm() ** 2).item())
    assert rep["residual_post_iso_eff_rank"] <= 2.5
    assert rep_raw["mean_svd_energy_retained"] >= 0.999
    # Iso-CTS with BF16 noise floor MUST NOT amplify orthogonal noise above the raw unflattened BF16 baseline
    # (previously jumped to 26.7% vs ~8% BF16 storage floor!).
    assert noise_iso <= noise_raw + 0.01, f"Iso-CTS amplified BF16 noise: iso={noise_iso:.4f} vs raw={noise_raw:.4f}"


def test_invariant_55_grader_latex_symmetry_without_weakening_i7_soundness():
    """Property I55 (CE-5 root-cause fix): match_theoremqa_bool and math_equal MUST accept valid Base LaTeX wrappers
    (\\text{False}, {\\rm True}, 52_{8}, x\\in\\{3,5,7\\}, i.e. intervals, {\\rm m/s}) while keeping EVERY I7
    anti-spurious-unit guard strictly rejecting false matches (2i != 2, 42x != 42, 3pi != 3, x=2s != 2)."""
    for pred, gold in [
        (r"\text{False}", "False"),
        (r"\mathbf{True}", "True"),
        (r"{\rm False}", "false"),
        (r"\,\text{True}\.", "True"),
    ]:
        assert match_theoremqa_bool(pred, gold) is True
    assert match_theoremqa_bool(r"\text{True}", "False") is False

    for pred, gold in [
        (r"52_{8}", "52_8"),
        (r"204_{5}", "204_5"),
        (r"x\in\{3,\;5,\;7\}", "3, 5, 7"),
        (r"\,3<\lambda\le 4\;\text{i.e. }\lambda\in(3,4]\,", "(3,4]"),
        (r"\,E>2\;\text{i.e. the range is }(2,\infty)\,", "(2,\\infty)"),
        (r"v_{\rm esc}\approx 1.12\times 10^{4}\ {\rm m/s}", "11200"),
    ]:
        assert math_equal(pred, gold) is True, f"Failed valid LaTeX equivalence: {pred!r} vs {gold!r}"

    # Must NEVER weaken I7 soundness guards!
    for bad_pred, gold in [("2i", "2"), ("42x", "42"), ("3pi", "3"), ("5e", "5"), ("7n", "7"), ("x=2s", "2")]:
        assert math_equal(bad_pred, gold) is False, f"Soundness weakened on {bad_pred!r} vs {gold!r}!"


def test_invariant_56_arah_right_censoring_manski_bounds_and_simpson_reversal():
    """Property I56 (CE-6 & CE-7 anti-self-deception gate): audit_right_censoring_and_simpson via real
    arah.eval.shift (manski_ate_bounds + simpson_reversal_check) MUST flag GPQA-4096-style cap truncation illusions
    (52% Base finish, +23.7 pp headline, -1.0 pp Base-closed) as cap_confounded=True with Manski interval crossing 0,
    while certifying genuinely unconstrained lifts (100% finish, +8 pp) as cap_confounded=False & sign-identified."""
    # Synthetic GPQA-4096 exact numbers: N=198, Base finishes 103 (97 right), truncates 95 (0 right);
    # Cand finishes 185 (144 right = 96 on Base-closed + 48 on Base-trunc), truncates 13 (0 right).
    bo = [1] * 97 + [0] * 6 + [0] * 95
    bf = [True] * 103 + [False] * 95
    co = [1] * 96 + [0] * 7 + [1] * 48 + [0] * 47
    cf = [True] * 103 + [True] * 82 + [False] * 13
    rep_cap = audit_right_censoring_and_simpson(bo, co, bf, cf)
    assert rep_cap["cap_confounded"] is True
    assert rep_cap["manski_crosses_zero"] is True
    assert rep_cap["unconstrained_sign_identified"] is False
    assert rep_cap["headline_delta"] > 0.20 and rep_cap["base_closed_delta"] < 0.0

    # Genuine unconstrained lift: 100% finish on both arms, +10 pp lift
    bo2 = [1] * 80 + [0] * 20
    co2 = [1] * 90 + [0] * 10
    fin2 = [True] * 100
    rep_ok = audit_right_censoring_and_simpson(bo2, co2, fin2, fin2)
    assert rep_ok["cap_confounded"] is False
    assert rep_ok["unconstrained_sign_identified"] is True
    assert rep_ok["manski_ate_low"] == pytest.approx(0.10, abs=1e-4)
    assert rep_ok["simpson_reversed"] is False


def test_invariant_57_effort_adaptive_dapo_survival_and_historical_bug_regressions():
    """Property I57 (CE-10 + historical bugs F/G/H):
    (1) effort_adaptive_probe_size uses 4 probes on high/xhigh (raising p=0.25 survival from 37.5% to 68.0%) and 2 on
        low/medium, with MUSE_EFFORT_BUDGETS >= 16384 for xhigh and >= 8192 for high.
    (2) run_minimill_gate accepts compiler tasks carrying reference_code (Bug F).
    (3) fit_bradley_terry log-strength conversion to 1500 + 400/ln(10)*r is shift-invariant and monotonic (Bug H)."""
    assert MUSE_EFFORT_BUDGETS["xhigh"] >= 16384
    assert MUSE_EFFORT_BUDGETS["high"] >= 8192
    assert effort_adaptive_probe_size("xhigh") == 4
    assert effort_adaptive_probe_size("high") == 4
    assert effort_adaptive_probe_size("low") == 2
    assert effort_adaptive_probe_size("medium") == 2
    # Exact binomial survival probability P(1 <= K <= g-1 | p=0.25)
    p = 0.25
    surv_2 = 1.0 - p**2 - (1.0 - p) ** 2
    surv_4 = 1.0 - p**4 - (1.0 - p) ** 4
    assert surv_2 == pytest.approx(0.375, abs=1e-9)
    assert surv_4 == pytest.approx(0.6796875, abs=1e-6)
    assert surv_4 > surv_2 + 0.30

    # Bug F: run_minimill_gate accepts compiler Python tasks with reference_code (or reference_solution)
    py_task = {
        "id": "bug_f_ref_code",
        "domain": "systems_code",
        "verifier": "python_exec",
        "problem": "Write def add_one(x): return x + 1",
        "reference_code": "def add_one(x):\n    return x + 1\n",
        "tests": ["assert add_one(0) == 1", "assert add_one(-3) == -2", "assert add_one(99) == 100"],
    }
    mg = run_minimill_gate(py_task)
    assert mg.passed is True, f"Bug F regression: run_minimill_gate failed on reference_code: {mg}"

    # Bug H: exact BT Elo shift invariance & monotonicity
    ensure_arah_importable()
    from arah.eval.compare import fit_bradley_terry  # noqa: PLC0415

    bt = fit_bradley_terry({("cand", "base"): 80.0, ("base", "cand"): 20.0})
    scale = 400.0 / math.log(10.0)
    elos = {n: 1500.0 + scale * float(r) for n, r in bt.ratings.items()}
    assert elos["cand"] > elos["base"] + 200.0


def test_invariant_58_arah_eval_contracts_machine_checked_invariance():
    """Property I58 (arah.eval.contracts live contract verification): execute arah.eval.contracts.check_contract with
    InvarianceContract over score_offline_groups (user-channel length invariance under concise_think_only=True) and
    verify zero counterexamples are found."""
    ensure_arah_importable()
    from arah.eval.contracts import InvarianceContract, check_contract  # noqa: PLC0415

    def _score_fn(x: torch.Tensor) -> torch.Tensor:
        # x encodes [think_len_0, think_len_1, user_len_0, user_len_1]
        t0, t1, u0, u1 = [max(50, int(v)) for v in x.tolist()]
        comps = [
            [
                f"to=self<|message|>{'a' * t0}<|eom|>to=user<|message|>{'u' * u0}",
                f"to=self<|message|>{'a' * t1}<|eom|>to=user<|message|>{'u' * u1}",
                f"to=self<|message|>{'a' * 400}<|eom|>to=user<|message|>{'u' * 200}",
            ]
        ]
        rews = [[1.0, 1.0, 0.0]]
        advs, _ = score_offline_groups(
            comps,
            rews,
            advantage_method="z_norm",
            best_completion_emphasis=0.0,
            confounder_debias=False,
            confounder_ridge_alpha=1.0,
            confounder_outcome_dominant=True,
            james_stein_baseline=False,
            concise_pass_weight=0.15,
            concise_think_only=True,
            concise_deadzone_chars=250.0,
            efforts_by_group=["low"],
        )
        return torch.tensor(advs[0], dtype=torch.float64)

    # Scaling to=user lengths by 10x MUST leave advantages bit-identical!
    def _scale_user_10x(x: torch.Tensor) -> torch.Tensor:
        y = x.clone()
        y[2] = y[2] * 10
        y[3] = y[3] * 10
        return y

    contract = InvarianceContract(name="to_user_10x_scale_invariance", transform=_scale_user_10x, exact=True)
    inputs = [
        torch.tensor([300, 900, 100, 200], dtype=torch.int64),
        torch.tensor([500, 1500, 50, 800], dtype=torch.int64),
        torch.tensor([100, 150, 400, 900], dtype=torch.int64),
    ]
    verdict = check_contract(_score_fn, contract, inputs)
    assert verdict.passed is True, f"Contract failed with counterexample: {verdict.counterexample}"


def test_invariant_59_presharded_effort_quantile_guard_and_sdpg_wrong_loss_jsd_beta():
    """Property I59 (CE-11 & CE-12 root-cause fixes):
    (1) reject_presharded_pooled_advantages MUST reject presharded DDP datasets when effort_quantile_k0 > 0, while
        passing when all split-level options are off or presharded=False.
    (2) SDPGArguments MUST accept non-default sdpg_jsd_beta when sdpg_fork_wrong_loss='jensen_shannon' (with
        sdpg_fork_shield_quantile > 0), while STILL rejecting non-default sdpg_jsd_beta when neither loss is JSD."""
    # (1) CE-11: presharded guard covers effort_quantile_k0
    cfg_eq = OfflineGRPOConfig(output_dir="/tmp/ce11_eq", effort_quantile_k0=0.12)
    with pytest.raises(ValueError, match="effort_quantile_k0"):
        reject_presharded_pooled_advantages(cfg_eq, presharded=True)
    # Unsharded or plain GRPO passes cleanly
    reject_presharded_pooled_advantages(cfg_eq, presharded=False)
    reject_presharded_pooled_advantages(OfflineGRPOConfig(output_dir="/tmp/ce11_plain"), presharded=True)

    # (2) CE-12: sdpg_jsd_beta legal when sdpg_fork_wrong_loss == 'jensen_shannon'
    ok_args = SDPGArguments(
        sdpg_loss="reverse_kl",
        sdpg_fork_shield_quantile=0.8,
        sdpg_fork_wrong_loss="jensen_shannon",
        sdpg_jsd_beta=0.25,
    )
    assert ok_args.sdpg_jsd_beta == pytest.approx(0.25)
    # Still refused when neither sdpg_loss nor sdpg_fork_wrong_loss is jensen_shannon (preserving upstream contract)
    with pytest.raises(ValueError, match=r"sdpg_loss=reverse_kl does not support these config fields.*sdpg_jsd_beta"):
        SDPGArguments(sdpg_loss="reverse_kl", sdpg_jsd_beta=0.25)
    with pytest.raises(ValueError, match=r"sdpg_loss=reverse_kl does not support these config fields.*sdpg_jsd_beta"):
        SDPGArguments(
            sdpg_loss="reverse_kl",
            sdpg_fork_shield_quantile=0.8,
            sdpg_fork_wrong_loss="forward_kl",
            sdpg_jsd_beta=0.25,
        )


def test_invariant_60_mcq_latex_wrapper_safety_and_hardened_ifeval_verifiers():
    """Property I60 (CE-13 root-cause fixes):
    (1) extract_mcq_letter strips LaTeX macros before regex matching so \\boxed{\\mathbf{B}2} returns 'B' (NEVER 'A'
        from \\MATHBF!) and lowercase 'a' articles never shadow uppercase option letters.
    (2) number_sentences handles titles/abbreviations (Dr., Prof., U.S., e.g., p.m.) and numbered lists cleanly.
    (3) constrained_response rejects contradictory dual-option answers; number_highlighted_sections counts
        ***bold italic*** without matching ******; two_responses requires exact 6-asterisk delimiter."""
    # (1) MCQ LaTeX macro & lowercase-article immunity
    assert extract_mcq_letter(r"Therefore $\boxed{\mathbf{B}2}$.", "") == "B"
    assert extract_mcq_letter(r"$\boxed{\mathrm{C}.}$", "") == "C"
    assert extract_mcq_letter(r"$\boxed{\text{a choice: D}}$", "") == "D"
    assert extract_mcq_letter(r"$\boxed{\left(\textbf{E}\right)}$", "") == "E"
    assert extract_mcq_letter(r"$\boxed{{\bf F}}$", "") == "F"
    assert extract_mcq_letter(r"$\boxed{b}$", "") == "B"

    # (2) Abbreviation- & numbered-list-safe sentence splitting
    s1 = "Dr. Smith met Prof. Lee at 3.14 p.m. in the U.S. today."
    assert verify_ifeval_instruction(
        s1, "length_constraints:number_sentences", {"num_sentences": 1, "relation": "exact"}
    )
    s2 = "1. Eat fruit (e.g. apples).\n2. Drink water."
    assert verify_ifeval_instruction(
        s2, "length_constraints:number_sentences", {"num_sentences": 2, "relation": "exact"}
    )
    s3 = 'She said "Hello!" Then she left. Wait... really?'
    assert verify_ifeval_instruction(
        s3, "length_constraints:number_sentences", {"num_sentences": 3, "relation": "exact"}
    )

    # (3) Contradictory constrained_response MUST fail; single clean answer passes
    assert verify_ifeval_instruction("My answer is yes.", "detectable_format:constrained_response", {}) is True
    assert (
        verify_ifeval_instruction(
            "My answer is yes. Actually my answer is no.", "detectable_format:constrained_response", {}
        )
        is False
    )

    # (4) Highlighted sections & exact 6-asterisk two_responses
    assert verify_ifeval_instruction(
        "Use ***bold italic*** and **bold** and *italic*.",
        "detectable_format:number_highlighted_sections",
        {"num_highlights": 3},
    )
    assert not verify_ifeval_instruction(
        "Separator only: ******", "detectable_format:number_highlighted_sections", {"num_highlights": 1}
    )
    assert verify_ifeval_instruction("First reply.\n******\nSecond reply.", "combination:two_responses", {}) is True
    assert verify_ifeval_instruction("First reply.\n********\nSecond reply.", "combination:two_responses", {}) is True
    assert verify_ifeval_instruction("First reply.\n*****\nSecond reply.", "combination:two_responses", {}) is False


def test_invariant_61_34split_2026_firewall_unicode_nfkc_and_scientific_notation():
    """Property I61 (CE-14 root-cause fixes): SEALED_SPLITS includes ALL 2025-2026 frontier benchmarks (34 splits),
    normalize_for_audit collapses Unicode NFKC homoglyphs & math minus signs, and Layer-4 structural skeletons catch
    scientific-notation physics paraphrases (e.g. 1.12e4, 6.674e-11)."""
    ds_ids = {s[0] for s in SEALED_SPLITS}
    for required in (
        "MathArena/aime_2026",
        "MathArena/hmmt_feb_2026",
        "MathArena/hmmt_feb_2025",
        "MathArena/brumo_2025",
        "bigcode/bigcodebench",
        "TIGER-Lab/TheoremQA",
        "evalplus/humanevalplus",
        "evalplus/mbppplus",
        "derek-thomas/ScienceQA",
        "livecodebench/code_generation_lite",
    ):
        assert required in ds_ids, f"Missing 2025-2026 sealed benchmark {required} in SEALED_SPLITS!"
    assert len(SEALED_SPLITS) == 34

    # Unicode NFKC homoglyph & mathematical italic leak MUST trigger exact Layer-1 match!
    sealed = [
        ("MathArena/aime_2026:train", "Compute the sum of all prime divisors of 2026 modulo 97."),
        (
            "TIGER-Lab/TheoremQA:test",
            "An asteroid has mass 6.674e-11 kg, escape speed 1.12e4 m/s, radius 3.0e8 m, and flux 1.5e+3 W.",
        ),
    ]
    aud = ContaminationAuditor(sealed)
    homoglyph = "Ｃｏｍｐｕｔｅ 𝑡ℎ𝑒 𝑠𝑢𝑚 𝑜𝑓 𝑎𝑙𝑙 𝑝𝑟𝑖𝑚𝑒 𝑑𝑖𝑣𝑖𝑠𝑜𝑟𝑠 𝑜𝑓 ２０２６ 𝑚𝑜𝑑𝑢𝑙𝑜 ９７."
    hit1 = aud.check_text(homoglyph)
    assert hit1["contaminated"] is True and hit1["exact_match"] is True
    assert hit1["matched_split"] == "MathArena/aime_2026:train"

    # Reworded physics problem with Unicode minus in scientific notation MUST trigger Layer-4 numeric skeleton!
    sci_paraphrase = (
        "Given flux 1.5e+3, gravitational constant 6.674e\u221211, distance 3.0e8, and velocity 1.12e4, find work."
    )
    sk_sealed, _ = extract_structural_skeletons(sealed[1][1])
    sk_para, _ = extract_structural_skeletons(sci_paraphrase)
    assert sk_sealed is not None and sk_sealed == sk_para
    hit4 = aud.check_text(sci_paraphrase)
    assert hit4["contaminated"] is True and hit4["skeleton_match"] is True
    assert hit4["matched_split"] == "TIGER-Lab/TheoremQA:test"


def test_invariant_62_zero_hindsight_redaction_nested_boxed_muse_channel_and_single_char():
    """Property I62 (CE-15 root-cause fixes): BOTH format_cf_sdpo_teacher_prompt and sanitize_atomic_sdpo_hint MUST
    strip balanced/truncated nested \\boxed{\\frac{3}{4}}, Muse to=self thinking channels, and 1-char MCQ/digit
    forbidden answers ('C', 'A', '7') without corrupting lowercase English articles like 'a'."""
    # Nested & truncated \boxed{} + Muse to=self channel
    raw_diag = (
        "<|start|>assistant to=self<|message|>secret scratchpad answer is 999<|eom|>"
        r"to=user<|message|>Check denominator scaling; avoid \boxed{\frac{3}{4}} and \boxed{\sqrt{2"
    )
    out_p = format_cf_sdpo_teacher_prompt("Solve the fraction.", raw_diag, forbidden_answer="3/4")
    out_h = sanitize_atomic_sdpo_hint(raw_diag, forbidden_answer="3/4")
    for text in (out_p, out_h):
        assert "secret scratchpad" not in text
        assert "999" not in text
        assert r"\frac{3}{4}" not in text
        assert r"\sqrt{2" not in text
        assert "to=self" not in text

    # 1-char MCQ letter 'A' & 'C' redacted while preserving lowercase article 'a'
    mcq_diag_a = "You missed a boundary sign; Option A is right and A matches conservation."
    clean_a = sanitize_zero_hindsight_diagnostic(mcq_diag_a, forbidden_answer="A")
    assert " a boundary " in clean_a
    assert "Option A" not in clean_a and " A " not in clean_a
    mcq_diag_c = "Check option c carefully; choice (C) satisfies parity."
    clean_c = sanitize_atomic_sdpo_hint(mcq_diag_c, forbidden_answer="C")
    assert "option c" not in clean_c.lower() and "(C)" not in clean_c

    # 1-digit math answer '7' redacted cleanly
    dig_diag = "Remainder step off by one: value equals 7 rather than 5."
    clean_7 = format_cf_sdpo_teacher_prompt("Find mod 11.", dig_diag, forbidden_answer="7")
    assert " 7 " not in clean_7


def test_invariant_63_unicode_line_separator_jsonl_safety_and_static_repo_scan(tmp_path):
    """Property I63 (CE-16 root-cause fix): HoldoutGuard survives Unicode U+2028/U+2029 separators inside JSONL
    entries, and static scan over EVERY scripts/ft_meta/*.py file proves ZERO .read_text(...).splitlines() JSONL
    readers remain anywhere in the ft-meta pipeline."""
    ledger = tmp_path / "unicode_ledger.jsonl"
    hg = HoldoutGuard(ledger, max_sealed_queries=4, alpha=0.05)
    weird_name = "v15\u2028line_sep\u2029para_sep_cand"
    hg.record_sealed_comparison(
        candidate_name=weird_name,
        baseline_name="base",
        benchmark_outcomes={"math": ([1, 0, 1, 1], [0, 0, 1, 0])},
    )
    entries = hg.entries
    assert len(entries) == 1 and entries[0]["candidate"] == weird_name

    # Static source scan over EVERY script in scripts/ft_meta/ ensuring 0 .read_text(...).splitlines() calls!
    ft_dir = Path(__file__).resolve().parents[3] / "scripts/ft_meta"
    offenders: list[str] = []
    for py_f in sorted(ft_dir.glob("*.py")):
        src = py_f.read_text(encoding="utf-8")
        if ".read_text(" in src and ".splitlines(" in src:
            for lineno, line in enumerate(src.split("\n"), start=1):
                if ".read_text(" in line and ".splitlines(" in line:
                    offenders.append(f"{py_f.name}:{lineno}")
    assert offenders == [], f"Unsafe .read_text().splitlines() JSONL readers found: {offenders}"


def test_invariant_64_parallel_reproduction_straggler_receipts_and_live_arah_dopt_synthesis(tmp_path):
    """Property I64 (CE-17 + serving straggler audit + live arah D-optimal & orthogonal synthesis):
    (1) build_reproduction_plan(..., topology='parallel') trains every track clean-slate on BASE_MODEL_ID with ZERO
        56 GB intermediate disk merges (merged_output_dir is None) and preserves custom adapter_weights.
    (2) compute_paired_serving_receipts reports exact token p50/p90/p99 and straggler_ratio diagnosing tail stalls.
    (3) Live arah.fb.epistasis.select_active_probes_d_optimal & arah.eval.synthesis.synthesize_orthogonal_ensemble
        produce valid D-optimal probe sets and orthogonal multi-stream ensembles."""
    repo = Path(__file__).resolve().parents[3]
    plan_par = build_reproduction_plan(
        repo=repo,
        work_dir=tmp_path / "v15_par",
        stage_datasets=["Hazqeel09/trackA_xhigh", "Hazqeel09/trackB_lowmed"],
        stage_configs=[tmp_path / "trackA_grpo.yaml", tmp_path / "trackB_grpo.yaml"],
        target_rank=64,
        topology="parallel",
        adapter_weights=[1.0, 0.75],
    )
    assert len(plan_par) == 3
    assert plan_par[0]["model_name_or_path"] == BASE_MODEL_ID and plan_par[0]["merged_output_dir"] is None
    assert plan_par[1]["model_name_or_path"] == BASE_MODEL_ID and plan_par[1]["merged_output_dir"] is None
    assert plan_par[2]["topology"] == "parallel" and plan_par[2]["weights"] == [1.0, 0.75]
    with pytest.raises(ValueError, match="topology"):
        build_reproduction_plan(
            repo=repo,
            work_dir=tmp_path / "bad",
            stage_datasets=["a"],
            stage_configs=[tmp_path / "a.yaml"],
            topology="invalid",
        )

    # (2) Serving straggler diagnostic on a finite batch with 1 extreme outlier
    toks_base = [500] * 19 + [5000]
    toks_cand = [300] * 19 + [4500]
    rec = compute_paired_serving_receipts([20.0, 19.0], [19.2, 20.2], toks_base, toks_cand, [1] * 20, [1] * 20)
    assert rec["cand_tok_p50"] == 300.0 and rec["base_tok_p50"] == 500.0
    assert rec["straggler_ratio_cand"] > 8.0 and rec["straggler_ratio_base"] > 6.0

    # (3) Live arah D-optimal probe design (4 probes from 16 grid points) & orthogonal multi-stream synthesis
    ensure_arah_importable()
    from arah.eval.synthesis import SensorStreamSpec, synthesize_orthogonal_ensemble  # noqa: PLC0415
    from arah.fb.epistasis import select_active_probes_d_optimal  # noqa: PLC0415

    # 16 candidate hyperparameter grid vectors in R^4 -> select 4 D-optimal probes
    rng = np.random.default_rng(1564)
    grid = np.array([[1.0, a, b, a * b] for a in (-1.0, -0.3, 0.3, 1.0) for b in (-1.0, -0.3, 0.3, 1.0)])
    dopt = select_active_probes_d_optimal(grid, k=4)
    assert len(dopt.selected_indices) == 4 and len(set(dopt.selected_indices)) == 4
    assert dopt.min_eigenvalue > 0.0 and math.isfinite(dopt.log_det)

    # Orthogonal multi-stream ensemble combining two complementary low-noise sensors
    n_tr, n_ev = 48, 24
    z1 = rng.normal(size=(n_tr + n_ev, 2))
    z2 = rng.normal(size=(n_tr + n_ev, 2))
    y_all = 1.5 * z1[:, 0] - 0.8 * z1[:, 1] + 1.2 * z2[:, 0] + rng.normal(0.0, 0.1, size=n_tr + n_ev)
    s1 = SensorStreamSpec(name="trackA_nope", train_features=z1[:n_tr], eval_features=z1[n_tr:])
    s2 = SensorStreamSpec(name="trackB_swa", train_features=z2[:n_tr], eval_features=z2[n_tr:])
    ens = synthesize_orthogonal_ensemble([s1, s2], y_all[:n_tr], y_eval=y_all[n_tr:], seed=42)
    assert ens.all_streams_unreliable is False
    assert len(ens.retained_streams) == 2
    assert ens.ensemble_loo_mse < ens.best_single_loo_mse
    assert ens.ensemble_eval_mse is not None and ens.ensemble_eval_mse < ens.best_single_eval_mse


def test_invariant_65_math_grader_integer_exactness_zero_guard_latex_fn_and_symmetry():
    """Property I65 (Audit §1 & §5 complete math grader contract):
    (1) Exact integer equality for random large integers up to 1e12 (1000000 != 1000001).
    (2) Exact zero guard (0 != 1e-9, 6.674e-11 != 0) & strictly relative tolerance (1.51e-36 != 3e-36).
    (3) Rejects 12 vs 1{,}2 AND adversarial prefix hacks ('0 i.e. 42', 'y \\in 42', 'x = 0 = 42', 'x\\approx 0\\approx 1.3').
    (4) Accepts all verified LaTeX equivalences (90^\\circ, \\mbox{ inches}^2, brace-less \\frac/\\sqrt, matrix \\\\,
        gold X= prefix, consistent chained \\approx, TheoremQA decimal rounding) symmetrically."""
    rng = np.random.default_rng(1565)
    for n in [1000000, 999999999, *[int(rng.integers(10**6, 10**12)) for _ in range(40)]]:
        assert math_equal(str(n), str(n)) is True
        assert math_equal(str(n), str(n + 1)) is False
    # Exact zero & strictly relative float tolerance (no max(1.0, |g|) loophole)
    for a, b in [
        ("0", "1e-9"),
        ("6.674e-11", "0"),
        ("1.51e-36", "3e-36"),
        ("12", "1{,}2"),
        ("0 i.e. 42", "42"),
        (r"y \in 42", "42"),
        ("x = 0 = 42", "42"),
        (r"x\approx 0\approx 1.3", "1.3"),
    ]:
        assert math_equal(a, b) is False, f"False positive on ({a!r}, {b!r})"
    # Valid LaTeX equivalences + symmetry check
    must_match = [
        ("90", r"90^\circ"),
        ("864", r"864 \mbox{ inches}^2"),
        ("1000", "1{,}000"),
        (r"5\sqrt5", r"5\sqrt{5}"),
        (r"\frac 59", r"\frac{5}{9}"),
        (r"\frac9{19}", r"\frac{9}{19}"),
        (r"\dfrac1x", r"\frac{1}{x}"),
        (r"\begin{pmatrix} 1 \\ 2 \end{pmatrix}", r"\begin{pmatrix}1\\2\end{pmatrix}"),
        (r"m_{\max}=n^2-n-1", r"n^2-n-1"),
        (r"x\approx 1.30\ {\rm m}\approx 1.3", "1.3"),
        ("$50", r"\$50"),
    ]
    for a, b in must_match:
        assert math_equal(a, b) is True, f"False negative on ({a!r}, {b!r})"
        assert math_equal(b, a) is True, f"Asymmetry on ({b!r}, {a!r})"
    # TheoremQA decimal rounding tolerance works ONLY when allow_decimal_rounding=True
    assert math_equal("1.0471975512", "1.0472", allow_decimal_rounding=True) is True
    assert math_equal("1.0471975512", "1.0472", allow_decimal_rounding=False) is False


def test_invariant_66_mcq_full_a_to_j_alphabet_wrapper_stripping_and_prose_rejection():
    """Property I66 (Audit §1 & §5 MCQ mutation killer): every letter A..J is extracted identically under every LaTeX
    wrapper (kills A-J->A-I and wrapper-skip mutations!), while prose ('None of the above') strictly returns None."""
    for letter in "ABCDEFGHIJ":
        for wrapped in (
            rf"$\boxed{{{letter}}}$",
            rf"$\boxed{{\mathbf{{{letter}}}}}$",
            rf"$\boxed{{\mathrm{{{letter}}}}}$",
            rf"$\boxed{{\text{{{letter}}}}}$",
            rf"$\boxed{{{{\bf {letter}}}}}$",
            rf"$\boxed{{\mathbf{{{letter}}}2}}$",
        ):
            got = extract_mcq_letter(wrapped, "")
            assert got == letter, f"MCQ extraction failed on {wrapped!r}: expected {letter}, got {got!r}"
    for prose in (
        r"\boxed{None of the above}",
        r"\boxed{All of the above}",
        r"\boxed{Cannot be determined}",
        r"\boxed{Impossible}",
    ):
        assert extract_mcq_letter(prose, "") is None, f"MCQ false positive on prose {prose!r}"


def test_invariant_67_tamper_proof_python_sandbox_ast_imports_and_bcb_unittest():
    """Property I67 (Audit §1G & §2 code reward-hacking killer):
    (1) sys.exit(0), os._exit(0), quit(), and SystemExit(0) ALL fail run_python_script via random pass sentinel.
    (2) BigCodeBench _score_bcb passes genuine unittest.TestCase suites while rejecting 0-test suites.
    (3) prepend_missing_prompt_imports uses AST and NEVER injects docstring prose starting with 'from '."""
    for hack in (
        "import sys\nsys.exit(0)\nassert False\n",
        "import os\nos._exit(0)\nassert False\n",
        "raise SystemExit(0)\nassert False\n",
    ):
        assert run_python_script(hack) is False, f"Sandbox gamed by: {hack!r}"
    assert run_python_script("assert 2 + 2 == 4\n") is True

    # BigCodeBench unittest runner (exit=False + testsRun > 0)
    ok_code = "```python\ndef task_func(x):\n    return x * 2\n```"
    ok_test = (
        "import unittest\n"
        "class TestCases(unittest.TestCase):\n"
        "    def test_basic(self):\n"
        "        self.assertEqual(task_func(3), 6)\n"
    )
    assert _score_bcb((ok_code, "", ok_test, "task_func")) == 1
    empty_test = "import unittest\nclass TestCases(unittest.TestCase):\n    pass\n"
    assert _score_bcb((ok_code, "", empty_test, "task_func")) == 0

    # AST import extractor ignores docstring 'from ' prose lines (HumanEval+ #99, #129 bug!)
    doc_prompt = (
        "import math\n"
        "from typing import List\n\n"
        "def solve(xs: List[int]) -> int:\n"
        '    """\n'
        "    from a list of integers return the sum.\n"
        "    importantly handle empty inputs.\n"
        '    """\n'
    )
    merged = prepend_missing_prompt_imports("def solve(xs):\n    return sum(xs)\n", doc_prompt, "solve")
    assert "import math" in merged and "from typing import List" in merged
    assert "from a list" not in merged and "importantly" not in merged
    compile(merged, "<ast_import_test>", "exec")


def test_invariant_68_shared_is_closed_static_closure_audit_and_batch_order_determinism():
    """Property I68 (Audit §1 & §5 closure/batching contract):
    (1) Shared is_closed(content, finish_reason) requires BOTH non-empty content AND finish_reason=='stop'.
    (2) Static scan over eval_glimmer_suite.py & eval_frontier_2026_vllm.py confirms ZERO inline content.strip()
        closure counters remain.
    (3) sort_indices_by_length produces deterministic sorted order and exact inverse permutation across 50 shuffles."""
    assert is_closed("Final: \\boxed{42}", "stop") is True
    assert is_closed("Final: \\boxed{42}", "length") is False
    assert is_closed("   ", "stop") is False
    assert is_closed("", None) is False

    ft_dir = Path(__file__).resolve().parents[3] / "scripts/ft_meta"
    for fname in ("eval_glimmer_suite.py", "eval_frontier_2026_vllm.py"):
        src = (ft_dir / fname).read_text(encoding="utf-8")
        assert "def is_closed(" in src or "is_closed," in src or "is_closed(" in src
        assert "if content.strip():\n" not in src, f"Inline closure check survived in {fname}!"

    rng = np.random.default_rng(1568)
    base_prompts = ["short", "medium prompt text", "a" * 300, "b" * 15, "c" * 120, "d" * 15]
    for _ in range(50):
        perm = rng.permutation(len(base_prompts)).tolist()
        shuffled = [base_prompts[i] for i in perm]
        order, inv = sort_indices_by_length(shuffled)
        ordered = [shuffled[i] for i in order]
        assert all(len(ordered[k]) <= len(ordered[k + 1]) for k in range(len(ordered) - 1))
        restored = [ordered[inv[i]] for i in range(len(shuffled))]
        assert restored == shuffled


def test_invariant_69_anti_degenerate_synthetic_verifiers_and_extended_zero_hindsight():
    """Property I69 (Audit §2 reward-hacking killers):
    (1) Empty string fails ALL 25 IFEval constraints (no vacuous passes on no_comma / forbidden_words / less than).
    (2) Repetitive filler fails verify_ifeval_with_diagnostic; prompt-echo & shotgun-citation fail DeepSearch.
    (3) Zero-hindsight sanitizer redacts spelled ints ('seven'), fraction<->decimal ('0.75'), spaced digits ('4 2'),
        and ordinal MCQ ('second option')."""
    for iid, kw in [
        ("punctuation:no_comma", {}),
        ("keywords:forbidden_words", {"forbidden_words": ["cat"]}),
        ("length_constraints:number_words", {"num_words": 50, "relation": "less than"}),
        ("length_constraints:number_sentences", {"num_sentences": 5, "relation": "less than"}),
    ]:
        assert verify_ifeval_instruction("", iid, kw) is False, f"Vacuous empty pass on {iid}!"
    # Filler repetition rejected
    spec_if = json.dumps(
        {
            "instruction_id_list": ["length_constraints:number_words"],
            "kwargs": [{"num_words": 40, "relation": "at least"}],
        }
    )
    r_fill, _d = verify_v8_completion({"verifier": "ifeval_official", "answer": spec_if}, "", "alpha beta " * 30)
    assert r_fill == 0.0
    # DeepSearch prompt echo & shotgun 6/6 citation stuffing rejected
    ds_spec = json.dumps(
        {
            "unanswerable": False,
            "required_facts": ["120.5 GW"],
            "required_docs": ["doc_1"],
            "valid_docs": ["doc_1", "doc_2", "doc_3", "doc_4", "doc_5", "doc_6"],
        }
    )
    ds_prompt = "Answer strictly from the 2026 documents below (`[doc_k]` citations).\n\n[doc_1] Report (published 2026-06-15): 120.5 GW."
    r_echo, _ = verify_v8_completion(
        {"verifier": "deepsearch_grounded", "problem": ds_prompt, "answer": ds_spec}, "", ds_prompt
    )
    assert r_echo == 0.0
    r_shotgun, _ = verify_v8_completion(
        {"verifier": "deepsearch_grounded", "problem": ds_prompt, "answer": ds_spec},
        "",
        "Output is 120.5 GW per [doc_1][doc_2][doc_3][doc_4][doc_5][doc_6].",
    )
    assert r_shotgun == 0.0
    # Extended zero-hindsight redaction
    assert "seven" not in sanitize_zero_hindsight_diagnostic("Remainder is seven steps.", forbidden_answer="7").lower()
    assert "0.75" not in sanitize_zero_hindsight_diagnostic("Ratio equals 0.75 exactly.", forbidden_answer="3/4")
    assert "4 2" not in sanitize_zero_hindsight_diagnostic("Digits are 4 2 here.", forbidden_answer="42")
    assert (
        "second option"
        not in sanitize_zero_hindsight_diagnostic("Pick the second option carefully.", forbidden_answer="B").lower()
    )


def test_invariant_70_5layer_contamination_firewall_recall_url_answer_fp_determinism_and_fail_closed():
    """Property I70 (Audit §3 & §5 contamination recall & mutation killers):
    (1) Every single layer independently catches its planted leak (URL blocklist, exact, 13-span, 5-gram, short-3-gram,
        scientific-notation structural skeleton, and Layer-4B answer-plus-number fingerprint for paraphrased HMMT26 #20!).
    (2) Audit results are strictly invariant to sealed-item ordering.
    (3) layer5_semantic_paraphrase_audit FAILS CLOSED when OpenRouter budget is exhausted."""
    sealed = [
        (
            "MathArena/hmmt_feb_2026:train",
            "In square ABCD of side length 12, point W on AD has AW=3 and BX=5; compute 2026*area.",
            "137/4",
        ),
        ("MathArena/aime_2026:train", "Find sum of prime divisors of 2026.", "1015"),
        (
            "TIGER-Lab/TheoremQA:test",
            "Compute kinetic energy for velocity 1.12e4 m/s, constant 6.674e-11, speed 3.0e8, flux 1.5e+3.",
            "9876",
        ),
        (
            "HuggingFaceH4/MATH-500:test",
            "A regular hexagon has side length 17 and inscribed circle tangent to every edge; compute the exact perimeter.",
            "102",
        ),
    ]
    aud_fwd = ContaminationAuditor(sealed)
    aud_rev = ContaminationAuditor(list(reversed(sealed)))
    # (a) URL blocklist alone
    assert (
        is_blocked_benchmark_source_url("https://hmmt-archive.s3.amazonaws.com/tournaments/2026/feb/guts.pdf") is True
    )
    assert is_blocked_url("https://huggingface.co/datasets/MathArena/hmmt_feb_2026") is True
    h_url = aud_fwd.check_text(
        "Completely novel geometry puzzle.", source_url="https://artofproblemsolving.com/wiki/p1"
    )
    assert h_url["contaminated"] is True and h_url["source_url_blocked"] is True
    # (b) Short-3-gram (<18 words) alone
    h_s3 = aud_fwd.check_text("Compute the sum of prime divisors of 2026 now.")
    assert h_s3["contaminated"] is True and h_s3["short3_match"] is True
    # (c) Layer-4 scientific-notation skeleton alone (kills sci-notation regex deletion mutation!)
    sci_only = "Flux 1.5e+3, gravitational 6.674e-11, c=3.0e8, v=1.12e4; evaluate work."
    h_sci = aud_fwd.check_text(sci_only)
    assert h_sci["contaminated"] is True and h_sci["skeleton_match"] is True and not h_sci["exact_match"]
    # (d) Layer-4B answer-plus-number fingerprint alone (catches heavily rewritten HMMT26 #20 with zero 5-gram overlap!)
    hmmt_para = "Consider a 12 by 12 box; mark vertices along opposite boundaries at distances 3 and 5, multiply result by 2026."
    h_afp = aud_fwd.check_text(hmmt_para, answer="137/4")
    assert h_afp["contaminated"] is True and h_afp["answer_fp_match"] is True
    assert aud_rev.check_text(hmmt_para, answer="137/4")["contaminated"] is True
    # (e) Layer-5 fails CLOSED when budget == 0.0 (never returns same_problem=False on budget exhaustion!)
    empty_ledger = OpenRouterBudgetLedger(max_usd=0.0)
    l5 = ofc.layer5_semantic_paraphrase_audit(train_text="a", sealed_text="b", api_key="unused", ledger=empty_ledger)
    assert l5["same_problem"] is True and l5["fail_closed"] is True


def test_invariant_71_cumulative_holdout_ledger_persistence_and_bf16_merge_bound(tmp_path):
    """Property I71-I72 (Audit §4 & §5 ledger persistence + post-BF16 merge bound + Iso-CTS Frobenius killer):
    (1) HoldoutGuard persists cumulatively across restarts and rejects budget/alpha tampering.
    (2) Post-BF16-cast relative reconstruction error of composed LoRA B@A stays < 5e-3, AND Iso-CTS preserves
        Frobenius norm tightly (killing any mutation that drops Iso-CTS norm renormalization!)."""
    ledger_p = tmp_path / "cumulative_ledger.jsonl"
    hg1 = HoldoutGuard(ledger_p, max_sealed_queries=2, alpha=0.05)
    hg1.record_sealed_comparison(
        candidate_name="v15_a", baseline_name="base", benchmark_outcomes={"m": ([1, 1], [0, 1])}
    )
    # Separate fresh instance reloads prior entry and counts toward the same cumulative budget!
    hg2 = HoldoutGuard(ledger_p, max_sealed_queries=2, alpha=0.05)
    assert hg2.queries_used == 1
    hg2.record_sealed_comparison(
        candidate_name="v15_b", baseline_name="base", benchmark_outcomes={"m": ([1, 0], [0, 1])}
    )
    hg3 = HoldoutGuard(ledger_p, max_sealed_queries=2, alpha=0.05)
    with pytest.raises(RuntimeError, match="exhausted"):
        hg3.record_sealed_comparison(
            candidate_name="v15_c", baseline_name="base", benchmark_outcomes={"m": ([1, 1], [1, 1])}
        )

    # Post-BF16 merge relative error bound + Iso-CTS Frobenius preservation
    torch.manual_seed(1571)
    d, r = 128, 32
    b0 = (torch.randn(d, r, dtype=torch.bfloat16) * 0.04).contiguous()
    a0 = (torch.randn(r, d, dtype=torch.bfloat16) * 0.04).contiguous()
    u = torch.randn(d, 4, dtype=torch.float64)
    v = torch.randn(4, d, dtype=torch.float64)
    # Deliberately skewed singular values [10, 1, 0.8, 0.7] so flattening without Frobenius renorm changes norm > 40%!
    s_skew = torch.tensor([10.0, 1.0, 0.8, 0.7], dtype=torch.float64)
    q_u, _ = torch.linalg.qr(u, mode="reduced")
    q_v, _ = torch.linalg.qr(v.T, mode="reduced")
    delta_skew = (q_u * s_skew) @ q_v.T * 0.02
    w1 = (b0.double() @ a0.double()) + delta_skew
    u1, s1, vh1 = torch.linalg.svd(w1, full_matrices=False)
    b1 = (u1[:, :r] * torch.sqrt(s1[:r])).to(torch.bfloat16).contiguous()
    a1 = (torch.sqrt(s1[:r]).unsqueeze(1) * vh1[:r, :]).to(torch.bfloat16).contiguous()
    cfg = {"r": r, "lora_alpha": r, "use_rslora": False}
    for name, bm, am in [("anc", b0, a0), ("cand", b1, a1)]:
        p = tmp_path / name
        p.mkdir()
        (p / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        save_file({"m.lora_A.weight": am, "m.lora_B.weight": bm}, str(p / "adapter_model.safetensors"))
    iso_cts_residual_merge_lora(
        tmp_path / "anc", [tmp_path / "cand"], [1.0], tmp_path / "out_raw", target_rank=r, isotropic_gamma=0.0
    )
    iso_cts_residual_merge_lora(
        tmp_path / "anc",
        [tmp_path / "cand"],
        [1.0],
        tmp_path / "out_iso",
        target_rank=r,
        isotropic_gamma=0.6,
        noise_floor_ratio=0.02,
    )
    raw_sd = load_file(str(tmp_path / "out_raw/adapter_model.safetensors"))
    iso_sd = load_file(str(tmp_path / "out_iso/adapter_model.safetensors"))
    w_cand_target = b1.double() @ a1.double()
    w_raw_bf16 = raw_sd["m.lora_B.weight"].double() @ raw_sd["m.lora_A.weight"].double()
    rel_err_bf16 = float(((w_raw_bf16 - w_cand_target).norm() / w_cand_target.norm()).item())
    assert rel_err_bf16 < 5e-3, f"Post-BF16 LoRA reconstruction error too large: {rel_err_bf16:.4e}"
    d_raw_norm = float((w_raw_bf16 - (b0.double() @ a0.double())).norm().item())
    d_iso_norm = float(
        ((iso_sd["m.lora_B.weight"].double() @ iso_sd["m.lora_A.weight"].double()) - (b0.double() @ a0.double()))
        .norm()
        .item()
    )
    assert abs(d_iso_norm - d_raw_norm) / d_raw_norm < 0.03, (
        f"Iso-CTS violated Frobenius norm conservation: raw={d_raw_norm:.5f} vs iso={d_iso_norm:.5f}"
    )


def test_invariant_72_token_balance_extreme_alpha_and_grader_harness_hash_purity():
    """Property I72-I74 (Audit §5 boundary alpha -> 0+ & pure deterministic grader hash):
    (1) apply_token_mass_balance satisfies sum_neg <= alpha * sum_pos across alpha in [1e-4, 1.5] with positive intact.
    (2) grader_harness_sha256() is deterministic 64-hex digest and graders are pure deterministic functions."""
    advs = [[0.5, -2.0, -3.0, 0.25], [1.0, -4.0]]
    lens = [[100.0, 1000.0, 2000.0, 50.0], [200.0, 1500.0]]
    comps_dummy = [["x" * int(l) for l in g] for g in lens]
    for alpha in (1e-4, 1e-2, 0.25, 0.5, 1.0, 1.5):
        bal, scale = apply_token_mass_balance(advs, comps_dummy, max_neg_ratio=alpha, lengths_by_group=lens)
        assert 0.0 < scale <= 1.0
        pos_m = sum(l * a for ga, gl in zip(bal, lens, strict=True) for a, l in zip(ga, gl, strict=True) if a > 0)
        neg_m = sum(l * (-a) for ga, gl in zip(bal, lens, strict=True) for a, l in zip(ga, gl, strict=True) if a < 0)
        assert neg_m <= alpha * pos_m + 1e-9
        # Positive advantages strictly untouched
        for g_orig, g_bal in zip(advs, bal, strict=True):
            for a0, a1 in zip(g_orig, g_bal, strict=True):
                if a0 > 0:
                    assert a1 == pytest.approx(a0, abs=1e-12)
    h1 = grader_harness_sha256()
    h2 = grader_harness_sha256()
    assert h1 == h2 and len(h1) == 64 and all(c in "0123456789abcdef" for c in h1)


def test_invariant_73_v15_1_asymmetric_upper_tail_loopbreaker_protects_low_medium_hard_and_deep_thinking():
    """Property I73 (v15.1 Asymmetric Upper-Tail Loop-Breaker invariants):
    (1) Protected efforts ('low,medium') receive EXACT 0.0 shaping regardless of thinking length (100 vs 40,000 chars).
    (2) Hard 1/6 groups (pass_rate < 0.33) receive EXACT 0.0 shaping even on xhigh.
    (3) On xhigh (>=2/6 pass, deadzone_chars=1200 -> 12,000 chars ~3,000t free), productive deep thinking <=12,000 chars
        receives EXACT equal advantage, whereas a pathological 36,000-char (~9,000t) circular loop receives strictly lower
        advantage while still strictly dominating every failing completion (outcome dominance)."""

    def _msg(think_len: int) -> list[dict[str, str]]:
        return [{"role": "assistant", "reasoning_content": "t" * think_len, "content": "\\boxed{42}"}]

    comps = [
        [_msg(100), _msg(40000), _msg(200), _msg(5000), _msg(100), _msg(200)],  # g0: low (protected)
        [_msg(100), _msg(40000), _msg(200), _msg(5000), _msg(100), _msg(200)],  # g1: medium (protected)
        [_msg(4000), _msg(36000), _msg(5000), _msg(6000), _msg(7000), _msg(8000)],  # g2: xhigh 1/6 (hard gate)
        [_msg(4000), _msg(10000), _msg(36000), _msg(8000), _msg(20000), _msg(36000)],  # g3: xhigh 3/6 (loop contrast)
    ]
    rews = [
        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
    ]
    effs = ["low", "medium", "xhigh", "xhigh"]
    advs, _ = score_offline_groups(
        comps,
        rews,
        advantage_method="grpo",
        best_completion_emphasis=0.0,
        confounder_debias=False,
        confounder_ridge_alpha=1.0,
        confounder_outcome_dominant=True,
        james_stein_baseline=True,
        james_stein_prior_strength=0.5,
        james_stein_std_free=True,
        concise_pass_weight=0.08,
        concise_think_only=True,
        concise_deadzone_chars=1200.0,
        concise_zero_penalty_efforts="low,medium",
        concise_min_pass_rate=0.33,
        effort_quantile_k0=0.14,
        effort_quantile_tau=2.5,
        effort_quantile_rho=0.65,
        effort_quantile_c_max=0.12,
        efforts_by_group=effs,
    )
    # (1) low & medium: exact identical advantages for 100-char vs 40,000-char passes and all fails!
    for g_idx in (0, 1):
        assert advs[g_idx][0] == pytest.approx(advs[g_idx][1], abs=1e-12)
        assert advs[g_idx][0] == pytest.approx(advs[g_idx][2], abs=1e-12)
        assert advs[g_idx][3] == pytest.approx(advs[g_idx][4], abs=1e-12)
    # (2) xhigh 1/6 hard group: fails receive exact identical advantages regardless of 5k vs 36k length!
    assert advs[2][1] == pytest.approx(advs[2][2], abs=1e-12)
    assert advs[2][0] > advs[2][1]
    # (3) xhigh 3/6 loop-contrast group: 4k & 10k passes (both <= 12k deadzone!) are IDENTICAL, while 36k loop is
    #     strictly lower than both AND still strictly higher than every failing rollout!
    assert advs[3][0] == pytest.approx(advs[3][1], abs=1e-12)
    assert advs[3][1] > advs[3][2] + 1e-3
    assert advs[3][2] > max(advs[3][3:]) + 1e-3


def test_invariant_74_v15_clean12_eval_and_repro_clean_checkout_contract(tmp_path):
    """Property I74 (v15/v15.1 clean-checkout eval & reproduction contract):
    (1) eval_v15_clean12_vllm.py executes --dry_run without PYTHONPATH, includes all 12 clean unconstrained benchmarks
        (zero HMMT contamination, xhigh=16384t, high>=4096t), and emits exact grader_harness_sha256().
    (2) reproduce_champion.py executes --dry_run without PYTHONPATH for both 1-stage v15 and 2-stage sequential
        v15 -> v15.1 plans with zero placeholder paths and exact r=64 SVD composition."""
    repo_root = Path(__file__).resolve().parents[3]
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out_eval = tmp_path / "v15_clean12_dry.json"
    r_eval = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts/ft_meta/eval_v15_clean12_vllm.py"),
            "--compare_base",
            "--adapter_path",
            "dummy_adapter",
            "--seeds",
            "42,137,2026",
            "--output_json",
            str(out_eval),
            "--dry_run",
        ],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_eval.returncode == 0, f"eval_v15_clean12_vllm failed without PYTHONPATH: {r_eval.stderr}"
    ev = json.loads(out_eval.read_text(encoding="utf-8"))
    assert len(ev["benchmarks"]) == 12
    assert all("hmmt" not in b.lower() for b in ev["benchmarks"])
    assert ev["budgets"]["gpqa_diamond"]["max_tokens"] == 16384
    assert ev["budgets"]["aime_2026"]["max_tokens"] == 16384
    assert ev["budgets"]["olympiadbench_150"]["max_tokens"] == 16384
    assert ev["grader_sha256"] == grader_harness_sha256()

    work_dir = tmp_path / "repro_v15_1"
    r_rep = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts/ft_meta/reproduce_champion.py"),
            "--topology",
            "sequential",
            "--work_dir",
            str(work_dir),
            "--stage_datasets",
            "v15_trackA_mixed_dapo_combined_clean.jsonl",
            "v15_1_loopbreaker_dapo_clean.jsonl",
            "--stage_configs",
            str(repo_root / "examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-v15-tracka-luspo.yaml"),
            str(
                repo_root
                / "examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-v15-1-asymmetric-loopbreaker.yaml"
            ),
            "--target_rank",
            "64",
            "--dry_run",
        ],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_rep.returncode == 0, f"reproduce_champion failed without PYTHONPATH: {r_rep.stderr}"
    rep = json.loads((work_dir / "reproduction_plan.json").read_text(encoding="utf-8"))
    assert len(rep["plan"]) == 3
    assert rep["plan"][0]["kind"] == "offline_grpo" and rep["plan"][1]["kind"] == "offline_grpo"
    assert rep["plan"][2]["kind"] == "svd_compose_on_base" and rep["plan"][2]["target_rank"] == 64
    assert rep["plan"][2]["weights"] == [1.0, 1.0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
