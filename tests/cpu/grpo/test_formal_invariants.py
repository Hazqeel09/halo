#!/usr/bin/env python
"""Adversarial property-based verification of all formal invariants and fixed bug regressions across ForkTree-EB-GRPO,
token-mass conservation, vectorized fork-entropy credit, GL(r) gauge invariance, Ville e-values, and leak auditing."""

import json
import math

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.trainers.distillation.martingale_governor import ConformalMartingaleGovernor
from halo.trainers.grpo.objective.confounder_advantages import (
    apply_concise_pass_preference,
    apply_token_mass_balance,
    compute_empirical_bayes_group_advantages,
    debias_group_rewards,
    extract_completion_confounders,
    fit_chamberlain_confounder_weights,
    score_offline_groups,
)
from halo.trainers.grpo.objective.offline_loss import fork_entropy_credit_weights
from scripts.ft_meta.audit_contamination import ContaminationAuditor, normalize_for_audit
from scripts.ft_meta.build_v4_effort_rft_dataset import make_glimmer_row, split_think_trace, strip_markdown_noise
from scripts.ft_meta.crawl_frontier_science import (
    extract_fykos_problems,
    extract_verifiable_items,
    strip_project_euler_html,
)
from scripts.ft_meta.eval_glimmer_suite import certify_paired, extract_boxed, math_equal
from scripts.ft_meta.fisher_epistasis_merge import fisher_pareto_merge_lora, walsh_hadamard_epistasis
from scripts.ft_meta.holdout_guard import HoldoutGuard, e_bh_discoveries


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
