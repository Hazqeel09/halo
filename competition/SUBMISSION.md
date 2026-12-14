# Halo Competition Submission — `ft-meta` (`meta-models/Muse-Glimmer-30B`, Clean-Slate LUSPO-DAPO)

**Track:** `ft-meta` | **Base Model:** `meta-models/Muse-Glimmer-30B` (`rev 1297fd7dfeac4598948a5d15886968435c81c2b7`) | **Public Fork Branch:** `Hazqeel09/halo@work` | **Model:** [`Hazqeel/muse-glimmer-30b-luspo-lora`](https://huggingface.co/Hazqeel/muse-glimmer-30b-luspo-lora) (`sha256: d0fc6c4eedd4ee3c`) | **Dataset & Receipts:** [`Hazqeel/muse-glimmer-30b-luspo-rlvr`](https://huggingface.co/datasets/Hazqeel/muse-glimmer-30b-luspo-rlvr) | **Writeup Space:** [`Hazqeel/muse-glimmer-30b-luspo-halo`](https://huggingface.co/spaces/Hazqeel/muse-glimmer-30b-luspo-halo) | **Post:** [X](https://x.com/catqeel/status/2132362742447378863)

## What Changed and Why

Earlier length-penalized GRPO runs achieved large token savings (`-43.9%`) under tight caps but failed unconstrained `16K` capability auditing (`Both-Closed` Primary Pool `-0.04 pp`, General Guard `-1.85 pp`, `p=0.0127`) because brevity pressure and `dr_grpo` length scaling truncated productive reasoning and eroded `IFEval`/`MMLU-Pro`. We engineered a zero-new-dependency post-training and formal verification suite inside `halo/` and `scripts/ft_meta/` verified by **74 machine-checked property invariants (`I1–I74`)**:

- **Clean-Slate LUSPO-DAPO + Std-Free EB + PBA Base Anchor (`halo/trainers/grpo/objective/confounder_advantages.py`, `halo/trainers/grpo/objective/offline_loss.py`, `examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-luspo.yaml`):** Token-equal `loss_type=dapo` (LUSPO, `arXiv:2602.05261`), std-free Beta-Binomial Empirical Bayes shrinkage with bounded collapse guard, PBA base KL anchor (`kl_beta=0.03`, `arXiv:2607.20543`), fork-entropy credit, negative `min_log_prob=-3.0` flooring, `drop_degenerate_groups=true`, and **zero length penalties** trained directly on fresh `Base` in **25.9 min on `1× B200`** (`3.44M` unmasked tokens, zero intermediate merges, `100.0%` exact `r=64` PEFT weights).
- **Asymmetric Upper-Tail Loop-Breaker (`examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-loopbreaker.yaml`, Invariant `I73`):** Effort-protected `concise_zero_penalty_efforts="low,medium"`, difficulty-gated `concise_min_pass_rate=0.33`, channel-separated `concise_think_only=true` deadzone (`~1.5Kt` free on `high`, `~3.0Kt` free on `xhigh`), and upper-tail `effort_quantile_rho=0.65` loop pruning.
- **Zero-Contamination Firewall & Unconstrained Certification (`scripts/ft_meta/audit_contamination.py`, `scripts/ft_meta/eval_muse_clean12_vllm.py`, `scripts/ft_meta/whitecircle_policy_guard.py`):** 5-layer 34-split contamination firewall (`0` leaks vs `61,119` sealed items; `HMMT25/26` and synthetic evals excluded), tamper-proof Python sandbox, fixed symmetric graders (`grader_sha256: fb1136eabbbf20b2`), live White Circle 7-policy guard (`275/275` training groups clean), cumulative `HoldoutGuard` ledger (`2/4` sealed queries used), and offline `arah v1.3.3` Manski/Simpson/e-BH auditing.

## Certified Unconstrained `16K` Results vs Pinned `Base` (`meta-models/Muse-Glimmer-30B`)

| Clean Independent Benchmark / Audit (`grader_sha256: fb1136ea`) | N | Budget | Base | **LUSPO-DAPO (Q1 Champion)** | Loop-Breaker (Q2 Ablation) |
|---|---:|---|---:|---:|---:|
| **Primary Capability Pool (10 Clean Sets)** | **2,450** | `3K–16K` | **68.12%** | **69.47%** (`+1.35 pp`, `103W-70L`, `p=0.0147`, **BothCl `+1.23 pp` `p=0.0124`, `EB e=9.67`**) | 69.27% (`+1.14 pp`, `p=0.0415`, BothCl `+1.05 pp`) |
| **All 12 Clean Independent Sets** | **3,791** | `2K–16K` | **73.28%** | **74.18%** (`+0.90 pp`, `135W-101L`, `p=0.0315`, **BothCl `+0.86 pp` `p=0.0216`, BT `+50.4`**) | 73.96% (`+0.69 pp`, `p=0.105`, BothCl `+0.66 pp`) |
| **General Non-Inferiority Guard** (`IFEval-541` + `MMLU-Pro-800`) | 1,341 | `2,048t` | 82.70% | **82.77%** (`+0.07 pp`, `32W-31L`, **BothCl `+0.23 pp`**; `IFEval -0.55`, `MMLU +0.50`) | 82.55% (`-0.15 pp`, BothCl `0.00 pp`) |
| `TheoremQA-400` / `SuperGPQA-400` / `MATH-500` | 1,300 | `4K–8K` | 58.0/52.3/92.6 | **60.8 / 54.5 / 93.8%** (`+2.75 / +2.25 / +1.20 pp`) | **62.5** / 52.8 / **94.2%** (`+4.50 / +0.50 / +1.60 pp`, `-3.4%` to `-7.2%` tok) |
| `GPQA-Diamond` / `OlympiadBench-150` (`xhigh`) | 348 | `16,384t` | 79.3 / 12.0 | **80.3 / 14.0%** (`+1.01 / +2.00 pp`, `GPQA` closed `88.9→90.4%`) | 74.2 / **14.7%** (`-5.05 / +2.67 pp`, `-2.5%` tok) |
| `HumanEval+` / `MBPP+` / `BigCodeBench-200` | 742 | `3K–4K` | 85.4/82.0/48.0 | **87.8 / 82.3** / 47.5% (`+2.44 / +0.26 / -0.50 pp`) | 86.6 / **82.3 / 49.0%** (`+1.22 / +0.27 / +1.00 pp`) |
| 3-Seed `T=0.6` `BRUMO 2025` / `AIME 2026` (`avg@3` \| `pass@3`) | 60×3 | `16,384t` | 71.1\|80.0 / 80.0\|83.3 | **82.2\|90.0%** (`+11.11 pp`) / 73.3\|83.3% | 77.8\|86.7% / **80.0\|86.7%** (`+3.34 pp pass@3`) |
| **Zero-Shot Multimodal VLM** (`ScienceQA-64` + `MMMU-60`) | 124 | `1K–1.5K` | 80.65% | **82.26%** (`+1.61 pp`, `MMMU 68.3%→75.0%`, zero VLM training) | 81.45% (`+0.81 pp`, `SQA 92.2%` parity) |
| **`<|eom|>` Probe-SD + WCP** (`alpha=0.10`, GPQA 16K) | 198 | `16,384t` | — | **ECE 0.0709**, Cov **98.0%**, Selective Acc **`92.0→97.62%`** `@84%` | **ECE 0.0460**, Cov **96.0%**, Selective Acc `94.0→94.44%` |
| **White Circle 7-Policy Paired Clean Rate** (`840` checks/arm) | 60×2 | `2K–16K` | 95.00% | **96.67%** (`2` vs `3` flags, `0` reward-hacking/code/GPQA/IFEval flags) | **96.67%** (`2` vs `3` flags, `0` reward-hacking) |
| **Matched Merged-BF16 Serving** (`med 2K N=512` \| `xhigh 8K N=128`) | 512\|128 | `B=64` | 102.4/101.5s \| 213.8s | 105.0s (`0.976×`, `+0.95%` tok) \| — | **100.3s (`1.013×`, `-1.5%` tok) \| 203.7s (`1.050×`, `p50 -28.7%`)** |

## Reproduce & Evaluate

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/ft_meta/reproduce_champion.py --topology parallel --work_dir /tmp/repro_luspo --stage_datasets Hazqeel/muse-glimmer-30b-luspo-rlvr --stage_configs examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-luspo.yaml --target_rank 64
python scripts/ft_meta/eval_muse_clean12_vllm.py --model_name_or_path meta-models/Muse-Glimmer-30B --model_revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --adapter_path Hazqeel/muse-glimmer-30b-luspo-lora --compare_base --seeds 42,137,2026 --output_json /tmp/muse_clean12_eval.json
```

## Builds On & Honest Limitations

Built on White Circle Halo (`d1828363`), `meta-models/Muse-Glimmer-30B`, LUSPO (`arXiv:2602.05261`), DAPO, Dr. GRPO, PBA (`arXiv:2607.20543`), ThinkPrune (`arXiv:2504.01296`), MiniMax-M4, ROSD (`arXiv:2605.28014`), Iso-CTS (`arXiv:2502.04959`), Probe-SD, Tibshirani WCP, Tufa Labs notes, and `arah v1.3.3` (offline CPU audit only). **Limitations disclosed candidly:** (1) LUSPO-DAPO delivers statistically significant Primary (`+1.35 pp`, `p=0.0147`, BothCl `+1.23 pp` `p=0.0124`) and All-12 (`+0.90 pp`, `p=0.0315`) capability lift without general degradation (`+0.07 pp`), but did not reach our aggressive `+2.00 pp` pre-registered target and its General Guard 95% CI low is `-1.04 pp`; (2) `Base` repeatability noise floor under native FA4 is `4.78%` item flips (`GPQA -4.04 pp` rep1 vs rep2); (3) single-stage LUSPO-DAPO retains `Base`'s hard-problem `16K` loops (`AIME 2026` 3-seed `avg@3` `80.0→73.3%`, passing `66/67` = `98.5%` when closed while `23/90` hit the 16K cap), which our companion Asymmetric Loop-Breaker ablation resolves (`p50 -28.7%`, `AIME pass@3 86.7%`) at the trade-off of a `-5.05 pp` GPQA dip and synthetic Dev-Val ATEM drift.

## Acknowledgment

- Rules read and accepted by: `@Hazqeel09`, 2026-12-09
