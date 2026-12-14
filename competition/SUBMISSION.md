# Halo Competition Submission: Clean-Slate LUSPO-DAPO for Muse-Glimmer-30B

**Track:** `ft-meta` | **Model:** `meta-models/Muse-Glimmer-30B` (`rev 1297fd7dfeac4598948a5d15886968435c81c2b7`, Apache-2.0) | **Public Fork Branch:** `Hazqeel09/halo@work` | **Weights:** [`Hazqeel/muse-glimmer-30b-luspo-lora`](https://huggingface.co/Hazqeel/muse-glimmer-30b-luspo-lora) | **Dataset:** [`Hazqeel/muse-glimmer-30b-luspo-rlvr`](https://huggingface.co/datasets/Hazqeel/muse-glimmer-30b-luspo-rlvr) | **Writeup:** [`Hazqeel/muse-glimmer-30b-luspo-halo`](https://huggingface.co/spaces/Hazqeel/muse-glimmer-30b-luspo-halo) | **Post:** [X](https://x.com/catqeel/status/2132362742447378863)

## What Changed and Why

Standard Reinforcement Learning with Verifiable Rewards (RLVR) divides each reply's loss by its token length, which shrinks gradients on long proofs and rewards short answers under tight token limits [1, 2]. Raising reply limits to 16,384 tokens and comparing only questions where both models finished showed that earlier length-penalized checkpoints eroded general skills instead of lifting real reasoning.

We trained a clean single-stage rank-64 stock-PEFT LoRA adapter (`728` finite bf16 tensors, zero intermediate merges) from fresh `meta-models/Muse-Glimmer-30B` inside White Circle Halo (`halo/` and `scripts/ft_meta/`) with zero additions to `pyproject.toml` or `uv.lock`. Seventy-four executable property tests (`I1` to `I74`) verify our loss, advantage, firewall, and grading rules before training:

- **Token-equal LUSPO-DAPO (`halo/trainers/grpo/objective/offline_loss.py`):** Normalizes by active completion tokens per step (`loss_type: dapo`) [1, 3] with zero length penalties in 25.9 minutes on 1x B200.
- **Std-free Empirical Bayes and base anchoring (`halo/trainers/grpo/objective/confounder_advantages.py`):** Shrinks group rewards without standard-deviation distortion [2], drops degenerate all-pass and all-fail groups [3], anchors to fresh base with Proximal Base Anchoring (`kl_beta=0.03`) [4], floors negative log probabilities at `-3.0`, and boosts high-entropy reasoning forks.
- **Clean firewall and policy guard (`scripts/ft_meta/audit_contamination.py`, `scripts/ft_meta/whitecircle_policy_guard.py`):** Checks exact, n-gram, paraphrase, and answer overlaps against 61,119 sealed items across 34 splits (`0` leaks across 275 training groups; `275/275` clean on 7 White Circle policies; `HMMT25/26` excluded).

## Headline Unconstrained Results vs Base

Measured on Modal 1x B200 (`vllm-0.32.0`, native FA4, sorted-length batching, shared `is_closed(content, finish_reason)` gating, `grader_sha256: fb1136ea`, HoldoutGuard Query 1/4, audited with offline `arah v1.3.3` [10]):

| Clean Independent Pool or Benchmark | N | Budget | Base | LUSPO-DAPO | Manifest Paired Evidence |
|---|---:|---|---:|---:|---|
| **Primary Capability Pool (10 clean sets)** | **2,450** | 3,072t to 16,384t | **68.12%** | **69.47%** | **+1.35 pp** (`103W-70L`, `p=0.0147`; Both-Closed **+1.23 pp**, `68W-41L`, `p=0.0124`, `e=9.67`, BT `+67.1`) |
| **All 12 Clean Independent Sets** | **3,791** | 2,048t to 16,384t | **73.28%** | **74.18%** | **+0.90 pp** (`135W-101L`, `p=0.0315`; Both-Closed **+0.86 pp**, `p=0.0216`, BT `+50.4`) |
| **General Guard (IFEval-541 + MMLU-Pro-800)** | 1,341 | 2,048t | 82.70% | **82.77%** | **+0.07 pp** (`32W-31L`, Both-Closed `+0.23 pp`; `IFEval` 90.76% to 90.20%, `MMLU-Pro` 77.25% to 77.75%) |
| `TheoremQA-400` / `SuperGPQA-400` / `MATH-500` | 400 / 400 / 500 | 4,096t to 8,192t | 58.00 / 52.25 / 92.60% | **60.75 / 54.50 / 93.80%** | Both-Closed `+2.35` / `+1.79` / `+0.84` pp (`19W-8L`, `21W-12L`, `15W-9L`) |
| `GPQA-Diamond` / `OlympiadBench-150` | 198 / 150 | 16,384t | 79.29 / 12.00% | **80.30 / 14.00%** | `GPQA` `14W-12L` (closed 88.9% to 90.4%); `OlympiadBench` `8W-5L` (Both-Closed `+3.64 pp`) |
| `HumanEval+` / `MBPP+` / `BigCodeBench-200` | 164 / 378 / 200 | 3,072t to 4,096t | 85.37 / 82.01 / 48.00% | **87.80 / 82.28** / 47.50% | Both-Closed `+3.12` / `+0.82` / `0.00` pp (`7W-3L`, `6W-5L`, `8W-9L`) |
| `BRUMO 2025` / `AIME 2026` (3-seed `T=0.6` `avg@3`) | 30x3 each | 16,384t | 71.11 / 80.00% | **82.22** / 73.33% | `BRUMO` `+11.11 pp` (`pass@3` 80.00% to 90.00%); greedy `BRUMO` 73.33% to 66.67%, greedy `AIME` 73.33% to 73.33% |
| Zero-shot VLM (`ScienceQA-64` + `MMMU-60`) | 124 | multimodal | 80.65% | **82.26%** | **+1.61 pp** (`MMMU` 68.3% to 75.0%, zero VLM training data) |
| Probe-SD + WCP / White Circle 7-policy audit | 198 / 60 paired | 840 checks/arm | n/a / 95.00% | `ECE 0.0709` / **96.67%** | Selective GPQA 92.0% to 97.62% at 98.0% coverage [8]; `0` reward-hacking flags |

## Reproduce and Evaluate

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/ft_meta/reproduce_champion.py --topology parallel --work_dir /tmp/repro_luspo --stage_datasets Hazqeel/muse-glimmer-30b-luspo-rlvr --stage_configs examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-luspo.yaml --target_rank 64
python scripts/ft_meta/eval_muse_clean12_vllm.py --model_name_or_path meta-models/Muse-Glimmer-30B --model_revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --adapter_path Hazqeel/muse-glimmer-30b-luspo-lora --compare_base --seeds 42,137,2026 --output_json /tmp/muse_clean12_eval.json
```

## Reused Work and What This Does Not Cover

Built on White Circle Halo (`d1828363`), `meta-models/Muse-Glimmer-30B`, LUSPO (`arXiv:2602.05261`) [1], Dr. GRPO (Liu et al., 2025) [2], DAPO (Yu et al., 2025) [3], PBA (`arXiv:2607.20543`) [4], ThinkPrune (`arXiv:2504.01296`) [5], MiniMax-M4 (Eqs. 26 to 31, Mill gate) [6], ROSD (`arXiv:2605.28014`) and Iso-CTS (`arXiv:2502.04959`) [7], Probe-SD and Tibshirani Weighted Conformal Prediction [8], Tufa Labs sampler-parity notes [9], and offline CPU auditor `arah v1.3.3` [10].

**Limits:** (1) Primary Capability gain (`+1.35 pp`) misses our internal `+2.00 pp` target, and the General Guard 95% CI lower bound sits at `-1.04 pp`. (2) Native FA4 greedy repeatability flips `4.78%` of items across `N=1,403` (`GPQA` rep1 vs rep2 `-4.04 pp`). (3) Single-stage LUSPO-DAPO keeps Base's unclosed 16,384t loops on AIME 2026 (`25.6%` [`23/90`] unclosed across 3 seeds despite `98.5%` [`66/67`] closed accuracy; medium serving `+0.95%` tokens). Our companion Asymmetric Loop-Breaker ablation (`Query 2/4`) cuts median `xhigh` thinking tokens by `-28.7%` and hits `1.050x` serving speedup, `86.7%` AIME `pass@3`, `94.20%` MATH-500, and `+4.50 pp` TheoremQA at the cost of a `-5.05 pp` GPQA dip.

## Acknowledgment

- Rules read and accepted by: `@Hazqeel09`, 2026-12-09
