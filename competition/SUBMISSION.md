# Halo Competition Submission Draft — WIP (`ft-meta`, `final_review: false`, Pre-`v15.0` Honest Audit Baseline)

> **Audit Retraction Notice (2026-12-10):** Earlier internal draft numbers (`+4.20 pp` across 20 benchmarks) have been **withdrawn** following a full forensic audit of our graders, token caps, and dataset provenance. Specifically: (1) `HMMT Feb 2025` and `HMMT Feb 2026` were found contaminated by scraped `hmmt-archive`/`MathArena` paraphrases and are **excluded** from all claims; (2) `12/20` benchmarks truncated Base at `4,096t` (`Base` finished only `52.0%` on `GPQA-4096`), inflating capped deltas; and (3) `IFEval-AtLeast-Stress-200` and `ATEM-DAG-39` share generators with training and are **excluded** as non-independent. All numbers below were re-scored offline from saved raw generations using our fixed symmetric graders (`scripts/ft_meta/rescore_raw_generations.py`, `grader_sha256: b30417f6b199...`) pending clean-slate unconstrained `16,384t` `v15.0` certification.

**Track:** `ft-meta` | **Base Model:** `meta-models/Muse-Glimmer-30B` (`rev 1297fd7dfeac4598948a5d15886968435c81c2b7`) | **Branch:** `work` (`final_review: false`) | **Audited Pre-`v15` Checkpoint:** `v14C_full100_r64` (`728` tensors, `r=64`, stock PEFT)

## What Changed and Why

We implement a zero-new-dependency post-training & verification suite inside `halo/` and `scripts/ft_meta/`:

- **Proportional-Gap Outcome-Dominant Channel-Separated Deadzone EB-Dr.GRPO (`halo/trainers/grpo/objective/confounder_advantages.py`, `halo/configs/grpo_offline.py`):** Exact single-SVD LOO-PRESS NNLS-Ridge Chamberlain debiasing, domain-stratified std-free Beta-Binomial shrinkage with bounded homogeneous collapse guard (`m_cap`), effort-decayed quantile shaping scaled proportionally to `tier_gap` (proven non-inverting for all `tier_gap > 0`), channel-separated `concise_think_only`, effort-protected `concise_zero_penalty_efforts`, and JET/ALP `concise_min_pass_rate`.
- **Error-Localized Sampled-Token MOPD CISPO & Fork-Shielded SDPG (`halo/trainers/grpo/objective/offline_loss.py`, `halo/trainers/distillation/divergences.py`, `halo/trainers/distillation/martingale_governor.py`):** Negative-advantage `min_log_prob` flooring, ROSD top-quantile divergence localization, and anytime-valid conformal martingale collapse governance.
- **BF16-Safe Float64 `Iso-CTS` + 4-Way Protected Fisher SVD & 5-Layer 34-Split Contamination Firewall (`scripts/ft_meta/fisher_epistasis_merge.py`, `scripts/ft_meta/audit_contamination.py`):** Noise-floor-guarded isotropic merging, source-URL contest/benchmark blocklist, Layer-4B answer-plus-number fingerprinting, tamper-proof sentinel code sandbox, and `VLLM_BATCH_INVARIANT` + sorted-length deterministic evaluation.

## Honest Re-Scored `v14C_full100_r64` Audit Baseline (Offline Fixed-Grader Re-Score, Pre-`v15.0`)

| Audited Slice (Fixed Graders, `HMMT25/26` & Synthetic Sets Excluded) | N | Base | `v14C_full100` | Honest Delta & Interpretation |
|---|---:|---:|---:|---|
| **Clean Both-Closed Pooled (16 Independent Sets)** | **3,966** | **78.19%** | **78.62%** | **+0.43 pp** (`177W-160L`, `p=0.383`, statistically flat at `-43.9%` tokens) |
| **Clean Uncapped 7 (`Base` finish `>= 95%`)** | 2,783 | 82.39% | 82.25% | **-0.14 pp** (`107W-111L`, `p=0.839`, efficiency gain only; no capability claim) |
| **Uncapped Code & Math Highlights** (`BCB-200`/`HE+`/`MATH-500`) | 864 | 52.5/87.8/90.0 | **57.0/89.6/92.0** | **+4.50 / +1.83 / +2.00 pp** (`BothCl`: `+2.59 / +1.25 / +0.84 pp`) |
| **Known Regressions (Disclosed Candidly)** (`IFEval-541`/`MMLU-500`/`MMLU-F`) | 1,541 | 91.1/79.4/80.8 | 88.0/78.4/79.2 | **-3.14 / -1.00 / -1.60 pp** (real brevity regressions to be resolved in `v15.0`) |
| **Cap-Confounded Sets (Pending `16,384t` Unconstrained Rerun)** | 1,183 | `GPQA` 49.0% (`52%` fin.) | `GPQA` 72.7% (`-0.97 pp` BothCl) | Headline capped delta is a Base-truncation artifact; `v15.0` evaluates at `16,384t` |
| **Zero-Shot VLM** (`ScienceQA-IMG 64` + `MMMU-Val 60`) | 124 | 71.77% | **79.03%** | **+7.26 pp** (`10W-1L`, `p=0.012`, zero VLM training data) |

## Reproduce & Evaluate

```bash
python scripts/ft_meta/reproduce_champion.py --topology parallel --work_dir /tmp/repro_v15 --stage_datasets <PURGED_DATASET> --stage_configs examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-v14-deadzone.yaml --target_rank 64
VLLM_BATCH_INVARIANT=1 python scripts/ft_meta/eval_frontier_2026_vllm.py --budget_mode unconstrained --model_name_or_path meta-models/Muse-Glimmer-30B --model_revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --adapter_path <ADAPTER_DIR_OR_HF_REPO> --compare_base --seeds 42,137,2026 --output_json /tmp/frontier_2026_eval.json
```

## Builds On & Limitations

Built on White Circle Halo (`d1828363`), `meta-models/Muse-Glimmer-30B`, MiniMax-M4, LUSPO (`arXiv:2602.05261`), GFPO (Microsoft Research, 2025), ROSD (`arXiv:2605.28014`), RC-OPD (`arXiv:2610.03515`), CaSP (EMNLP 2026), PBA (`arXiv:2607.20543`), Iso-CTS (`arXiv:2502.04959`), Probe-SD, Tibshirani WCP, Tufa Labs notes, and `arah v1.3.3` (offline audit only). Limitations: `v14C_full100` does **not** yet demonstrate an uncapped capability lift (`-0.14 pp` on 7 clean uncapped benchmarks, `+0.43 pp` `p=0.383` on 16 clean both-closed sets) and exhibits real regressions on `IFEval-541` (`-3.14 pp`) and `MMLU-Pro` (`-1.00/-1.60 pp`); `HMMT25/26` are excluded due to upstream scrape contamination now purged across `416` vault rows.

## Acknowledgment

- Rules read and accepted by: `@Hazqeel09`, 2026-12-09
