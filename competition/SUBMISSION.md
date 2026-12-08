# Submission

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal
- Team lead: @Hazqeel09
- Branch of the public fork that holds the final code: work

## What changed and why

We added two modular, stock-PEFT-compatible post-training methods inside Halo for `meta-models/Muse-Glimmer-30B` (rev `1297fd7d`): (1) **EB-CGRPO** (`halo/trainers/grpo/objective/confounder_advantages.py`, `halo/configs/grpo_offline.py`, `halo/trainers/grpo/offline/`), which combines split-level pooled within-prompt Chamberlain ridge confounder debiasing (strict outcome dominance on discrete verifier tiers) with positive-part James-Stein empirical-Bayes baselines to rescue degenerate small-group RLVR batches; and (2) **Fork-SDPG** (`halo/configs/distillation.py`, `halo/trainers/distillation/{divergences,self_distillation,sdpg}.py`), which outcome-gates hindsight-collapse shielding on high-entropy reasoning forks inside Halo's chunked distillation sweep with zero extra forward passes. Phase-0 diagnostics on live Glimmer-30B weights confirmed asymmetric hindsight fork collapse (`+0.0263` nats on correct forks vs `-0.0426` nats on wrong rollouts) and falsified nonlinear AGOP probes against linear ridge across all 12 RoPE/NoPE layers, so AGOP-LoRA was intentionally omitted.

## Result

Measured on `1x RTX PRO 6000 Blackwell` (95 GiB, `--attn_implementation=sdpa`, LoRA `r=16, alpha=32`, 728 stock PEFT tensors, 16 steps, `seed=42`, `max_new_tokens=768`, `reasoning_effort=low`, `repeats=1` v1 proof-of-entry) on strictly held-out `HuggingFaceH4/MATH-500`:

- **Headline (MATH-500 greedy Pass@1, n=64):** `71.88%` (base) → **`79.69%`** (EB-CGRPO, `+7.81%` vs base, `+10.94%` vs stock Offline GRPO `68.75%`).
- **MATH-500 sampled Pass@4 (n=32, T=0.7):** `65.62%` (base) / `71.88%` (stock Offline GRPO) → **`81.25%`** (EB-CGRPO, `+15.63%` vs base).
- **MATH-500 sampled avg@4 (n=32, T=0.7):** `54.69%` (base) / `58.59%` (stock Offline GRPO) → **`68.75%`** (EB-CGRPO).
- **Response length & fork entropy:** greedy mean tokens `410.1` (base) → **`379.5`** (EB-CGRPO); top-20% fork entropy `0.7210` nats (base) / `0.6004` nats (stock Offline GRPO) → **`0.7789` nats** (EB-CGRPO).
- **Off-policy OpenR1-Math SDPG (slowdown/failure mode disclosed):** `17.19%` (stock SDPG) vs `21.88%` (Fork-SDPG); off-policy 1.5k-token R1 traces overran the 768-token eval cap (`~750` tokens), showing Glimmer self-distillation requires on-policy trajectories.

## How to reproduce

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-eb-cgrpo-lora.yaml --attn_implementation=sdpa --report_to=none
```

Requires `1x RTX PRO 6000` (95 GiB; ~2 minutes for 16 LoRA steps on cached `meta-models/Muse-Glimmer-30B`).

## What it builds on

Nothing beyond Halo (`base_commit: d18283633f241412d888c2d9a3c3858698be38bd`), `meta-models/Muse-Glimmer-30B`, `open-r1/OpenR1-Math-220k`, and `HuggingFaceH4/MATH-500`.

## Limits

This v1 proof-of-entry is single-seed (`seed=42`) on 64 greedy / 32 Pass@4 MATH-500 items and has not yet been scaled to full 500-problem 3-seed vLLM evaluation, general-capability retention checks, or on-policy Fork-SDPG. Plug-in normal James-Stein under-shrunk binary zero-variance groups (`js_shrinkage=0.975`), which v2 addresses with Beta-Binomial Empirical Bayes, privileged-teacher tie-breaking, and on-policy Fork-SDPG.

## Acknowledgment

- Rules read and accepted by: @Hazqeel09, 2026-12-08
