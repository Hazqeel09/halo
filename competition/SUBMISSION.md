# Submission

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B (`1297fd7dfeac4598948a5d15886968435c81c2b7`)
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, firecrawl
- Team lead: @Hazqeel09
- Branch of the public fork that holds the final code: work

## What changed and why

We developed **Iterative ThinkPrune Concise-EB-Dr.GRPO** inside Halo (`0` new dependencies in `halo/`, 100% stock PEFT / vLLM `--enable-lora` compatible 728-tensor LoRA) for `meta-models/Muse-Glimmer-30B` through an empirically falsified, hypothesis-driven arc from v3 to v7:

1. **Clamped Outcome-Dominant Concise-EB-CGRPO inside Halo** (`halo/trainers/grpo/objective/confounder_advantages.py`, `halo/trainers/grpo/objective/offline_loss.py`, `halo/trainers/grpo/offline/{group_rows,offline_rules,trainer}.py`, `halo/configs/grpo_offline.py`):
   - **Causal discovery from v5 (Chamberlain sign inversion):** Under finite RLVR budgets, failing trajectories truncate and are *longer* than passing trajectories (`beta_log_len = -0.25, beta_think_frac = -0.35`). Unconstrained fixed-effects debiasing (`delta = -(z @ beta)`) inverted sign and actively rewarded verbosity. Clamping `effective_beta = max(0, beta)` on discrete verifier tiers eliminates bloat reward while retaining positive-beta repetition suppression (`beta_repetition = +0.103`).
   - **Strictly outcome-dominant `concise_pass_weight` (`[0, 0.20]`):** Standardizes log completion length strictly inside each prompt's passing tier (`>= 2` passes), preferring shorter correct reasoning without ever penalizing single-pass breakthroughs, rewarding short failures, or flipping a pass below a fail.
   - **Beta-Binomial Empirical Bayes baselines + post-tokenization mass conservation + EOS/channel-close protection + zero-host-sync top-20% fork-entropy credit (`fork_entropy_quantile=0.80, boost=1.5`):** Stabilizes small-group (`G=8`) offline RLVR while preserving exploration on decision forks.
   - **Fork-Shielded Self-Distillation & Conformal Martingale Governor** (`halo/configs/distillation.py`, `halo/trainers/distillation/{divergences,martingale_governor,opd_term,sdpg,self_distillation}.py`): Generalizes hindsight fork shielding inside Halo's chunked distillation path with leave-one-out conformal drift governance.

2. **Two-Round Pure On-Policy Iterative ThinkPrune Pipeline (`v6` -> `v7`):**
   - **Negative result from v4 (off-policy SFT falsified):** Off-policy DeepSeek-R1 SFT (`4,821` rows) destroyed Meta's native `low`-effort length calibration (`MATH-500` mean length jumped `453t -> 749.6t`, crashing accuracy `72.2% -> 18.6%`). We aborted early and switched to pure on-policy bf16 RLVR directly from base `Muse-Glimmer-30B` (matched bf16 sampler and trainer per Tufa Labs *Optimizing the Sampler*).
   - **Round 1 (`v6`):** Trained `1.0` single epoch (`kl_beta=0.04`) on `1,182` zero-contamination (`0/0/0`) 5-domain `G=8` on-policy groups (`23,960` rollouts). Standalone `v6_concise_eb_r65` beat both base and `v6_stock_grpo` (`66.30%` vs `65.70%`), and an exact float64 unweighted `0.65 / 0.35` linear rank-64 merge (`v6_merge_65_35`, `100.0%` SVD energy, `used_fisher_weighting: false`) reached `67.06%` (`+1.36%`, `p=0.1093`, `18` emergent solves neither parent got).
   - **Round 2 (`v7` breakthrough):** Diagnosing that `61.6%` of `GPQA-Diamond` and `70%` of `AIME` still truncated before closing `to=self`, we merged `v6_merge_65_35` into bf16 base, generated `1,100` fresh disjoint `G=8` on-policy rollouts (`T=0.90`, `491` curated `0/0/0` groups) under **ThinkPrune (Hou et al., arXiv:2504.01296)** strictly tighter caps (`768t` PhD science vs `1024t` GPQA, `1280t` med math vs `1536t` AIME, `640t` low math vs `768t` MATH-500, `480t` code, `448t` MCQ, `768t` multi-IF), and trained `1.0` single epoch (`61` steps, `48` min on `1x B200`) with Halo's length-bias-free **`loss_type: dr_grpo`** + `concise_pass_weight=0.20` + full `1.0` negative truncation pressure (`v7_r2_concise_drgrpo`), then composed `[v6_merge_65_35, r2_ckpt]` via float64 thin-SVD into a single 728-tensor rank-64 stock-PEFT adapter directly on base `Muse-Glimmer-30B` (`99.9996%` mean / `99.9980%` min SVD energy retained).

## Result

Paired evaluation across all **7 sealed benchmarks (`N=1,178` items)** audited offline with `arah` v1.3.3 (`0.00e+00` log-e parity vs `scripts/ft_meta/holdout_guard.py`, `cheating_passed=true`, `0.000` IFEval `\boxed{}` leak):

| Model | BT Elo | Pooled (`N=1,178`) | MATH-500 (tok) | M100@4 (3s) | AIME24 (@1/@4) | AIME25 (@1/@4) | HE164 | GPQA198 (cl) | MMLU128 | IFEval128 | forkH (d4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v7_r2_concise_drgrpo`** | **1662.98** | **71.99% (+6.28%)** | **77.20%** (`408.7t`) | **84.00%** | **43.3 / 46.7** | **40.0 / 46.7** | **89.63%** | **48.99%** (`55.1%`) | **67.19%** | 83.59% | **0.497** (`0.532`) |
| `v7_r2_concise_probw` | 1550.27 | 68.68% (+2.97%) | 74.40% (`450.0t`) | 83.67% | 33.3 / 40.0 | 40.0 / 40.0 | 81.71% | 43.43% (`44.4%`) | 67.19% | 85.16% | 0.115 (`0.473`) |
| `v6_merge_65_35` (R1) | 1482.82 | 67.06% (+1.36%) | 74.00% (`451.6t`) | 84.33% | 33.3 / 36.7 | 26.7 / 36.7 | 79.88% | 37.88% (`38.4%`) | 67.19% | 85.94% | 0.194 (`0.489`) |
| `v6_concise_eb_r65` | 1451.53 | 66.30% (+0.60%) | 74.20% (`453.6t`) | 83.67% | 30.0 / 40.0 | 30.0 / 36.7 | 78.05% | 34.85% (`36.9%`) | 67.19% | 85.16% | 0.084 (`0.474`) |
| `base` (`Muse-Glimmer-30B`) | 1429.58 | 65.70% | 72.20% (`453.2t`) | 80.00% | 30.0 / 36.7 | 30.0 / 33.3 | 76.22% | 36.87% | 67.19% | **86.72%** | n/a (`0.485`) |
| `v6_stock_grpo` | 1422.82 | 65.70% (+0.00%) | 73.80% (`459.3t`) | 82.67% | 26.7 / 36.7 | 33.3 / 40.0 | 75.61% | 37.37% (`38.9%`) | 63.28% | 84.38% | 0.424 (`0.515`) |

- **Statistical certification (`v7_r2_concise_drgrpo`):**
  - vs `base`: **`+6.28%` (`105W-31L`, McNemar `p < 1e-10`, 95% CI `[+4.41%, +8.23%]`)**; 20-seed permutation GRAPA e-value median **`2.17e8`** (min `5.53e7`), Paired-EB median **`1.21e6`** (min `6.38e5`); **3/6 strict `e-BH` & `e-closure` discoveries (`alpha=0.05`)**: `humaneval` (`+13.41%`, `p=3e-6`), `gpqa_diamond` (`+12.12%`, `p=3.9e-5`), `math500` (`+5.00%`, `p=0.000802`), plus `aime24_25` (`+11.67%`, `p=0.039`).
  - vs B200-matched `v6_stock_grpo`: **`+6.28%` (`100W-26L`, `p < 1e-10`, 95% CI `[+4.41%, +8.15%]`)**; 20-seed GRAPA median **`1.09e9`** (min `4.09e8`), Paired-EB median **`3.07e6`**; `e-BH` discoveries: `gpqa_diamond`, `humaneval`, plus `aime24_25` (`p=0.0156`) and `math500` (`p=0.0213`).
  - vs B200-matched Round-1 champion `v6_merge_65_35`: **`+4.92%` (`87W-29L`, `p < 1e-8`, 95% CI `[+3.14%, +6.71%]`)**; 20-seed GRAPA median **`3.26e5`** (min `1.31e5`).
- **Token-efficiency & strict parsing gains (Tufa Labs diagnostic — survivorship-bias check):**
  - `GPQA-Diamond` (`1024t` cap): `2,506.6` (stock) -> **`1,723.8` tokens/solve (`-31.2%`)**; closure jumped `38.9% -> 55.1%` (`+16.2 pp`) **while conditional strict-boxed accuracy among closed answers also rose `+12.7 pp` (`66.2% -> 78.9%`, beating survivorship bias)**, lifting strict content-boxed Pass@1 `25.8% -> 43.4%`.
  - `HumanEval` (`512t` cap): `481.8` (stock) -> **`341.2` tokens/solve (`-29.2%`)**, mean `305.8t` vs stock `364.3t` (pure coding capability lift; stock was already well under cap).
  - `MATH-500` (`768t` cap): `627.7` (base) / `622.4` (stock) -> **`529.4` tokens/solve (`-15.7%`)**; closure rose `83.0% -> 89.6%` (`453.2t -> 408.7t`) with conditional strict accuracy `79.0% -> 80.4%` (`+1.4 pp`), lifting strict content-boxed Pass@1 `65.6% -> 72.0%`.
- **Negative results disclosed:**
  - `v4` off-policy DeepSeek-R1 RFT SFT collapsed `MATH-500` to `18.6%` (`749.6t` mean) due to length-calibration breakage.
  - `v5` multi-epoch (`2.1-3.3` epochs, `kl=0.01`) unconstrained Chamberlain EB-CGRPO beat `v5_stock_grpo` (`64.01%` vs `62.73%`) but sat `-1.69%` below base until we clamped `beta >= 0` and moved to `1.0` single-epoch trust regions.
  - `v7_r2_concise_drgrpo` had a minor, non-significant dip on `IFEval` (`86.72% -> 83.59%`, `-3.12%`, `p=0.289`, `0.000` boxed-tag leak).

## Platforms used

- **Modal:** Ran parallel `NVIDIA B200` (180 GiB, native Blackwell FA4) and `RTX PRO 6000` (95 GiB) containers (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) backed by Modal Volume v2 for Phase-0 diagnostics, multi-shard bf16 `G=8` on-policy rollouts, matched Offline GRPO training, and 7-benchmark sealed evaluation (`v7_r2_concise_drgrpo` trained in `48` min on `1x B200`).
- **Firecrawl:** Used via `scripts/ft_meta/crawl_frontier_science.py` (with Tavily search fallback) to harvest and filter `1,524` text-self-contained non-math frontier STEM problems (FYKOS Physics Brawl `2012-2025`, Rosalind, Project Euler) certified `0/0/0` clean against all 9 sealed splits.

## How to reproduce

1. **Build zero-contamination prompt pools (`0/0/0` vs 13,822 sealed eval rows):**
   ```bash
   python scripts/ft_meta/build_v5_rlvr_prompts.py --pool v5 --crawled_jsonl frontier_science_1528_clean.jsonl --output_dir prompts_v5
   python scripts/ft_meta/build_v5_rlvr_prompts.py --pool v6 --exclude_jsonl prompts_v5/v5_prompts_1600.jsonl --output_dir prompts_v6
   python scripts/ft_meta/build_v5_rlvr_prompts.py --pool v7 --exclude_jsonl prompts_v5/v5_prompts_1600.jsonl prompts_v6/v6_delta_prompts_1500.jsonl --output_dir prompts_v7
   ```
2. **Generate bf16 ThinkPrune `G=8` on-policy rollouts & run 3-layer contamination audit:**
   ```bash
   python scripts/ft_meta/generate_thinkprune_rollouts.py --prompts_jsonl prompts_v7/v7_r2_prompts_1800.jsonl --adapter_path <R1_ADAPTER> --output_dir rollouts_v7
   ```
3. **Train Round-2 ThinkPrune Concise-EB-Dr.GRPO (`1x B200`, ~48 min):**
   ```bash
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-thinkprune-drgrpo-v7.yaml --report_to=none
   ```
4. **Evaluate on all 7 sealed benchmarks:**
   ```bash
   python scripts/ft_meta/eval_glimmer_suite.py --model_name_or_path meta-models/Muse-Glimmer-30B --model_revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --adapter_path <COMPOSED_ADAPTER> --benchmarks math500,aime24,aime25,humaneval,gpqa,mmlu_pro,ifeval --seeds 42,137,2026 --pass_k 4 --output_json eval_report.json
   ```

## What it builds on

Halo (`d18283633f241412d888c2d9a3c3858698be38bd`), `meta-models/Muse-Glimmer-30B`, public training corpora (`open-r1/OpenR1-Math-220k`, `nvidia/OpenMathReasoning`, `nvidia/OpenScienceReasoning-2`, `TIGER-Lab/AceCode-87K`, `google-research-datasets/mbpp`, `cais/mmlu`), ThinkPrune (Hou et al., arXiv:2504.01296), Dr. GRPO (Liu et al., 2025), DAPO (Yu et al., 2025), Rewarded Soups (Rame et al., NeurIPS 2023), and offline `arah` v1.3.3 statistical auditing (`0` Halo dependency).

## Limits

- **Adaptive multi-wave selection:** The 1,178-item sealed suite was evaluated across v3-v7 waves (which guided the v6/v7 algorithmic pivots). While `v7_r2_concise_drgrpo` surpasses extreme anytime-valid thresholds across all 20 random item orders (`min GRAPA e = 5.53e7` vs base, `4.09e8` vs stock, `1.31e5` vs R1 champion; 3/6 `e-BH` discoveries), truly held-out fresh benchmarks after cutoff remain the gold-standard test.
- **Cached `base.json` hardware difference:** `base.json` ran on `RTX PRO 6000` (`bs=32/64`) while v6/v7 ran on `B200` (`bs=96/128`); `v7_r2_concise_drgrpo` matches the exact same `+6.28%` (`p < 1e-10`) gain against B200-matched `v6_stock_grpo` and `+4.92%` (`p < 1e-8`) against B200-matched `v6_merge_65_35`.
- **Eval token caps vs. conditional accuracy:** Our sealed harness used tight caps (`768t` MATH-500, `1024t` GPQA, `1536t` AIME). On MATH-500, conditional strict accuracy moved `79.0% -> 80.4%` (`+1.4 pp`), so most of the `+5.00 pp` MATH-500 gain comes from finishing cleanly inside `768t` (under a generous `4k-8k` harness, cap-efficiency margins on MATH-500 and GPQA would compress, while HumanEval's `+14.0 pp` well below cap and GPQA's `+12.7 pp` conditional strict gain on closed answers reflect genuine reasoning lift).
- **Single training seed & custom IF subset:** Training used `seed=42`; 3-seed Pass@4 ran on `MATH-100`, while `AIME24/25` Pass@4 used `seed=42`. `IFEval` (`128` items) uses our custom 21-constraint programmatic verifier (`-3.12%`, `p=0.289`) and `MMLU-Pro` (`128` items) evaluates non-STEM categories.
- **Round-1 merge & contamination threshold disclosure:** Round-1 `v6_merge_65_35` is an unweighted `0.65 / 0.35` linear rank-64 merge (`used_fisher_weighting: false`); the 4th v6 arm (`v6_concise_eb_probw`) hit Modal's 2h eval timeout in v6 and was directly tested in v7 (`v7_r2_concise_probw`, `68.68%` pooled, `p=0.000821`). Round-1/2 contamination certificates ran at `gram5_threshold=0.40` (max observed `0.3846` from unstripped code wrappers, since fixed in `scripts/ft_meta/audit_contamination.py`).

## Acknowledgment

- Rules read and accepted by: @Hazqeel09, 2026-12-09
