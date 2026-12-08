#!/usr/bin/env python
"""Walsh-Hadamard Boolean hypercube epistasis decomposition and diagonal Fisher-Pareto rank-preserving LoRA merging."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from scripts.ft_meta.crawl_frontier_science import extract_verifiable_items
from scripts.ft_meta.eval_glimmer_suite import (
    certify_paired,
    extract_boxed,
    extract_mcq_letter,
    math_equal,
    parse_muse_generation,
)
from scripts.ft_meta.fisher_epistasis_merge import (
    _svd_compress_low_rank_sum,
    fisher_pareto_merge_lora,
    walsh_hadamard_epistasis,
)
from scripts.ft_meta.fork_tree_rollouts import build_counterfactual_fork_group, select_peak_entropy_forks
from scripts.ft_meta.holdout_guard import HoldoutGuard, e_bh_discoveries


def test_walsh_hadamard_epistasis_recovers_exact_main_effects_and_synergy():
    """Planted 3-expert landscape with known additive main effects and pairwise synergy/interference."""
    scores = {}
    for x0 in (0, 1):
        for x1 in (0, 1):
            for x2 in (0, 1):
                # True synthetic Boolean landscape with additive + pairwise epistasis terms.
                y = 0.70 + 0.05 * x0 + 0.08 * x1 + 0.03 * x2 + 0.04 * (x0 * x1) - 0.02 * (x1 * x2)
                scores[(x0, x1, x2)] = y
    rep = walsh_hadamard_epistasis(scores, n_experts=3)
    assert rep["best_subset"] == [1, 1, 1]
    assert rep["best_score"] == pytest.approx(0.88)
    assert rep["base_score"] == pytest.approx(0.70)
    # Pairwise synergy of (0, 1) is +0.04, of (1, 2) is -0.02, of (0, 2) is 0.0.
    assert rep["pairwise_synergy"]["expert_0x1"] == pytest.approx(0.04, abs=1e-12)
    assert rep["pairwise_synergy"]["expert_1x2"] == pytest.approx(-0.02, abs=1e-12)
    assert rep["pairwise_synergy"]["expert_0x2"] == pytest.approx(0.0, abs=1e-12)
    assert 0.0 < rep["epistasis_fraction"] < 0.2


def test_svd_compress_low_rank_sum_is_exact_without_dense_materialization():
    gen = torch.Generator().manual_seed(0)
    b1, a1 = torch.randn(64, 4, generator=gen), torch.randn(4, 48, generator=gen)
    b2, a2 = torch.randn(64, 4, generator=gen), torch.randn(4, 48, generator=gen)
    b_m, a_m, retained = _svd_compress_low_rank_sum([b1, b2], [a1, a2], [0.6, 0.4], target_rank=8)
    assert retained == pytest.approx(1.0, abs=1e-10)
    exact = 0.6 * (b1 @ a1) + 0.4 * (b2 @ a2)
    torch.testing.assert_close(b_m @ a_m, exact, rtol=1e-5, atol=1e-5)


def test_fisher_pareto_merge_lora_preserves_orthogonal_channels_without_dilution(tmp_path):
    """On channels where expert 0 has high Fisher and expert 1 has zero Fisher, diagonal Fisher-Pareto merging keeps
    100% of expert 0's weight delta (no 50% linear-averaging dilution), and vice versa."""
    d_out, d_in, r = 16, 12, 4
    cfg = {"r": r, "lora_alpha": 8, "peft_type": "LORA"}
    k_a = "base_model.model.layers.0.mlp.up_proj.lora_A.weight"
    k_b = "base_model.model.layers.0.mlp.up_proj.lora_B.weight"

    gen = torch.Generator().manual_seed(5)
    b0 = torch.zeros(d_out, r)
    b0[:8] = torch.randn(8, r, generator=gen)
    a0 = torch.randn(r, d_in, generator=gen)
    b1 = torch.zeros(d_out, r)
    b1[8:] = torch.randn(8, r, generator=gen)
    a1 = torch.randn(r, d_in, generator=gen)

    # Diagonal Fisher: expert 0 owns rows 0..7, expert 1 owns rows 8..15.
    f0 = torch.zeros(d_out, r)
    f0[:8] = 10.0
    f1 = torch.zeros(d_out, r)
    f1[8:] = 10.0

    d0, d1, out = tmp_path / "e0", tmp_path / "e1", tmp_path / "merged"
    for d, st, f in ((d0, {k_a: a0, k_b: b0}, {k_b: f0}), (d1, {k_a: a1, k_b: b1}, {k_b: f1})):
        d.mkdir()
        (d / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        save_file(st, str(d / "adapter_model.safetensors"))
        save_file(f, str(d / "fisher.safetensors"))

    rep = fisher_pareto_merge_lora(
        [d0, d1],
        [0.5, 0.5],
        out,
        fisher_paths=[d0 / "fisher.safetensors", d1 / "fisher.safetensors"],
        target_rank=8,
    )
    assert rep["n_tensors"] == 2
    assert rep["used_fisher_weighting"] is True
    assert rep["mean_svd_energy_retained"] == pytest.approx(1.0, abs=1e-10)
    merged = load_file(str(out / "adapter_model.safetensors"))
    out_cfg = json.loads((out / "adapter_config.json").read_text(encoding="utf-8"))
    # Account for out_scale = alpha / target_rank vs expert scale = alpha / r: effective delta is (alpha/r_out) * B_m @ A_m
    eff_merged = (out_cfg["lora_alpha"] / out_cfg["r"]) * (merged[k_b] @ merged[k_a])
    eff_target = (8.0 / r) * (b0 @ a0 + b1 @ a1)  # 100% of each expert on its disjoint rows (ZERO 0.5 dilution!)
    torch.testing.assert_close(eff_merged, eff_target, rtol=1e-4, atol=1e-4)

    # Scale-invariance + dead-channel fallback: rescaling f0 by 1000x gives the identical merge, and dead rows
    # (zero Fisher on both experts) gracefully fall back to uniform scalar weights instead of zeroing out.
    f0_big = f0 * 1000.0
    f0_big[0] = 0.0
    f1_dead = f1.clone()
    f1_dead[0] = 0.0
    save_file({k_b: f0_big}, str(d0 / "fisher_big.safetensors"))
    save_file({k_b: f1_dead}, str(d1 / "fisher_dead.safetensors"))
    out2 = tmp_path / "merged_scale"
    fisher_pareto_merge_lora(
        [d0, d1],
        [0.5, 0.5],
        out2,
        fisher_paths=[d0 / "fisher_big.safetensors", d1 / "fisher_dead.safetensors"],
        target_rank=8,
    )
    m2 = load_file(str(out2 / "adapter_model.safetensors"))
    eff2 = (out_cfg["lora_alpha"] / out_cfg["r"]) * (m2[k_b] @ m2[k_a])
    # Rows 1..15 remain identical (100% scale-invariant); row 0 falls back cleanly to 0.5 * (b0[0] @ a0 + b1[0] @ a1).
    torch.testing.assert_close(eff2[1:], eff_target[1:], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(eff2[0], (8.0 / r) * 0.5 * (b0[0] @ a0 + b1[0] @ a1), rtol=1e-4, atol=1e-4)


def test_eval_verifiers_and_paired_statistical_certification():
    """Verify nested boxed parsing, symbolic math equality, Muse channel parsing, MCQ parsing, and exact McNemar +
    anytime-valid GRAPA e-values."""
    assert extract_boxed(r"Step 1: $\boxed{\frac{1}{2}}$ final $\boxed{\frac{3}{6}}$") == r"\frac{3}{6}"
    assert math_equal(r"\frac{3}{6}", "0.5")
    assert not math_equal("2", "3")

    r, c = parse_muse_generation(
        " to=self<|message|>check x=2<|eom|><|start|>assistant to=user<|message|>\\boxed{4}<|eot|>"
    )
    assert r == "check x=2" and c == "\\boxed{4}"
    assert extract_mcq_letter(r"Hence \boxed{G}.", "") == "G"

    # Identical models -> McNemar p=1, GRAPA e=1, delta=0
    tied = certify_paired([1, 0, 1, 1, 0], [1, 0, 1, 1, 0])
    assert tied["mcnemar_p_two_sided"] == pytest.approx(1.0)
    assert tied["grapa_e_value"] == pytest.approx(1.0)
    assert tied["delta"] == pytest.approx(0.0)

    # Clear improvement (18 wins, 2 losses out of 100) -> p < 0.001, GRAPA e > 20, 95% CI strictly > 0
    base = [1] * 60 + [0] * 40
    cand = [1] * 58 + [0] * 2 + [1] * 18 + [0] * 22
    cert = certify_paired(cand, base)
    assert cert["wins_a"] == 18 and cert["losses_a"] == 2
    assert cert["mcnemar_p_two_sided"] < 0.001
    assert cert["grapa_e_value"] > 20.0
    assert cert["bootstrap_95ci"][0] > 0.0


def test_frontier_science_crawler_parsers_extract_clean_verifiable_items():
    """Verify Rosalind bioinformatics and Olympiad math/physics markdown parsers and leakage guard."""
    rosalind_md = (
        "# Counting DNA Nucleotides\n\n"
        "A string is simply an ordered collection of symbols selected from some alphabet and formed into a word. "
        "Given a DNA string s of length at most 1000 nt, return four integers counting the respective number of "
        "times that the symbols 'A', 'C', 'G', and 'T' occur in s.\n\n"
        "## Sample Dataset\n```\nAGCTTTTCATTCTGACTGCAACGGGCAATATGTCTCTGTGTGGATTAAAAAAAGAGTGTCTGATAGCAGC\n```\n"
        "## Sample Output\n```\n20 12 17 21\n```\n"
    )
    bio_items = extract_verifiable_items(
        rosalind_md, domain="bio_comp", source_url="https://rosalind.info/problems/dna/"
    )
    assert len(bio_items) == 1
    assert bio_items[0]["answer"] == "20 12 17 21"
    assert bio_items[0]["verifier"] == "exact_output"

    phys_md = (
        "## Problem 1\n"
        "A block of mass 2 kg slides down a frictionless inclined plane of angle 30 degrees from rest over 10 meters. "
        "Taking g = 9.8 m/s^2, find its final speed in m/s.\n"
        "### Solution\n"
        "Using energy conservation v = sqrt(2 g L sin(30)) = sqrt(98) = 9.90. Therefore Final Answer: 9.90\n"
    )
    phys_items = extract_verifiable_items(phys_md, domain="physics", source_url="https://fykos.org/p1")
    assert len(phys_items) == 1
    assert phys_items[0]["answer"] == "9.90"
    assert "9.90" not in phys_items[0]["problem"]


def test_holdout_guard_enforces_query_budget_and_ebh_fdr_control(tmp_path):
    """HoldoutGuard tracks sealed evaluations in an append-only ledger, applies e-BH at alpha / max_queries,
    and refuses further queries once the sealed budget is exhausted."""
    ebh = e_bh_discoveries({"math": 150.0, "code": 50.0, "mmlu": 1.1}, alpha=0.05)
    assert set(ebh["discoveries"]) == {"math", "code"}
    assert ebh["n_discoveries"] == 2

    ledger = tmp_path / "sealed_ledger.jsonl"
    guard = HoldoutGuard(ledger, max_sealed_queries=2, alpha=0.05)
    base = [1] * 60 + [0] * 40
    win = [1] * 59 + [0] * 1 + [1] * 22 + [0] * 18
    e1 = guard.record_sealed_comparison(
        candidate_name="forktree_v3", baseline_name="base", benchmark_outcomes={"math": (win, base)}
    )
    assert e1["query_index"] == 1
    assert e1["query_alpha"] == pytest.approx(0.025)
    assert "math" in e1["e_bh"]["discoveries"]
    assert guard.queries_used == 1

    guard.record_sealed_comparison(
        candidate_name="forktree_v3", baseline_name="stock_grpo", benchmark_outcomes={"math": (win, base)}
    )
    assert guard.queries_used == 2
    with pytest.raises(RuntimeError, match="HoldoutGuard budget exhausted"):
        guard.record_sealed_comparison(
            candidate_name="third_peek", baseline_name="base", benchmark_outcomes={"math": (win, base)}
        )


def test_causal_fork_vine_peak_selection_and_counterfactual_group_builder():
    """Peak-entropy fork selector respects [min_frac, max_frac] and min_gap; counterfactual builder keeps mixed
    branches directly, pairs all-pass rescues with original failures, and drops unrescued 0-pass forks."""
    ents = [0.1] * 100
    ents[2] = 9.9  # Too early (< 10%), must be ignored
    ents[95] = 9.9  # Too late (> 80%), must be ignored
    ents[30] = 3.5
    ents[35] = 3.4  # Within min_gap=24 of 30, must be suppressed
    ents[65] = 2.8
    assert select_peak_entropy_forks(ents, max_forks=2, min_frac=0.10, max_frac=0.80, min_gap=24) == [30, 65]

    msgs = [{"role": "assistant", "content": f"ans {k}"} for k in range(4)]
    fails = [{"role": "assistant", "content": f"fail {k}"} for k in range(4)]

    # 0/4 branches flipped -> None
    assert (
        build_counterfactual_fork_group(
            "p", msgs, [0.0, 0.0, 0.0, 0.0], fails, domain="math", fork_index=30, fork_entropy=3.5
        )
        is None
    )
    # 2/4 mixed -> direct counterfactual contrast group
    grp_mix = build_counterfactual_fork_group(
        "p", msgs, [1.0, 0.0, 1.0, 0.0], fails, domain="math", fork_index=30, fork_entropy=3.5
    )
    assert grp_mix is not None and grp_mix["rewards"] == [1.0, 0.0, 1.0, 0.0] and grp_mix["fork_flip_rate"] == 0.5
    # 4/4 all branches flipped -> paired 2 shortest passes + 2 original failures
    grp_all = build_counterfactual_fork_group(
        "p", msgs, [1.0, 1.0, 1.0, 1.0], fails, domain="math", fork_index=30, fork_entropy=3.5
    )
    assert grp_all is not None and grp_all["rewards"] == [1.0, 1.0, 0.0, 0.0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
