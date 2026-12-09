# Halo Competition Submission (`ft-meta` + `modal`, `white-circle`, `openrouter`, `firecrawl`)

**Track:** `ft-meta` | **Base Model:** `meta-models/Muse-Glimmer-30B` (`rev 1297fd7dfeac4598948a5d15886968435c81c2b7`) | **Public Fork Branch:** `work` | **Champion Adapter:** `v14C_full100_r64` (`728` tensors, `r=64`, stock PEFT, SHA256 `3a46a052...`)

## What Changed and Why

Standard offline GRPO on `Muse-Glimmer-30B` suffers from three coupled failures: (1) noisy per-group reward variance and length-confounded advantages bloat chains of thought without raising accuracy; (2) uniform length penalties suppress `to=user` output length (collapsing `at least` instruction-following constraints) and clip `to=self` edge-case reasoning on short code prompts; and (3) naive multi-stage LoRA updates drift into high-curvature vision-bridge and DFlash-tap subspaces. We add a zero-new-dependency post-training suite inside `halo/` plus reproducible data/merge/eval tooling under `scripts/ft_meta/`:

- **Channel-Separated Deadzone EB-Dr.GRPO (`halo/trainers/grpo/objective/confounder_advantages.py`, `halo/configs/grpo_offline.py`):** `concise_think_only=True` restricts all length shaping to internal thinking (`to=self`) with identically zero penalty on user-facing responses (`to=user`); `concise_deadzone_chars=400.0` (scaled `1x/2.5x/5x/10x` by effort) prevents premature cognitive miserliness while pruning runaway tails. Paired with exact single-SVD LOO-PRESS NNLS-Ridge Chamberlain debiasing, domain-stratified std-free Beta-Binomial shrinkage, MiniMax-M4 effort-decayed quantile penalties, negative-EOS protection, and top-20% fork-entropy credit.
- **Verified-Expert Tri-Teacher On-Policy `V-MOPD` CISPO (`halo/trainers/grpo/objective/offline_loss.py`):** Mechanically verifies `{Base, v12A, v13}` teachers on each 40-split-clean prompt before distilling strictly on-policy student rollouts via Staged-Horizon Sampled-Token CISPO (`1024t -> 4096t`) + Schulman `k3` reverse-KL anchoring.
- **Float64 `Iso-CTS` + 4-Way Protected Fisher Consolidation (`scripts/ft_meta/fisher_epistasis_merge.py`):** Isotropically balances orthogonal capability residuals across `v13_0`, `v14A`, and `v14B` while damping protected curvature across Text, `ScienceQA-IMG` VLM validation, long-form IF/edge-code probes, and Muse's iRoPE/DFlash-tap layers (certified algebraically with `arah.edit.ProjectOutOp` at `0.0` protected leak). Candidate selection ran strictly on `465` zero-eval-overlap Dev-Val items (`v14C_full100`: `74.62%`, `#1` of 4).

## Headline Results (`Base` vs `v14C_full100_r64`, Stock `vLLM 0.32.0` bf16, `1x B200`, Strict `to=user` Pass@1)

| Suite / Benchmark | N | Base | `v14C_full100` | Delta & Efficiency |
|---|---:|---:|---:|---|
| **Grand-Pooled 20 Benchmarks (Headline)** | **4,671** | **69.43%** | **73.62%** | **+4.20 pp** (`380W-184L`, `p<1e-16`, `e=1.78e13`, `-43.9%` tok, Elo `1416.0->1544.5`) |
| **Frontier-14** (12 Frontier + GPQA/MATH 4096t) | 3,243 | 71.08% | **75.67%** | **+4.59 pp** (`269W-120L`, `e=8.93e10`, `479.0t` vs `894.1t`) |
| **Zero-Look Disjoint Fresh-Sealed-6** | 1,428 | 65.69% | **68.98%** | **+3.29 pp** vs Base (`+3.64 pp` vs `v13_0` `65.34%`, `111W-64L`, `p=4.7e-4`) |
| **Post-Cutoff Feb 2026 Math** (`AIME26` + `HMMT26`) | 63 | 23.81% | **53.97%** | **+30.16 pp** (`AIME 2026` `30.00%->66.67%`; `HMMT26` `18.18%->42.42%`) |
| **Generous 4096t Classic** (`GPQA` + `MATH-500`) | 698 | 73.64% | **83.09%** | **+9.46 pp** (`GPQA` `48.99%->72.73%`; `MATH-500` `83.40%->87.20%`) |
| **Code (4/4 >= Base)** (`HE+`/`MBPP+`/`BCB200`/`BCB-F`) | 820 | 87.2/79.6/51.5/42.3 | **88.4/80.7/56.5/42.3** | **+1.21 / +1.06 / +5.00 / +0.00 pp** in `2.16x-2.88x` fewer tokens |
| **Science & Agent** (`SuperGPQA`/`ThQA`/`ATEM`/`OB-F`) | 989 | 49.3/55.0/15.4/28.0 | **53.0/70.0/30.8/45.3** | **+3.67 / +15.00 / +15.39 / +17.33 pp** (`SuperGPQA-F` `54.00%->57.00%`) |
| **Instruction Following** (`Stress-200` / `IFEval-541`) | 741 | 92.50% / 90.94% | **95.00%** / 87.62% | **+2.50 pp** Stress (`+26.50 pp` vs `v13_0`); companion `v14C_wise85` `89.46%` (`p=0.23`) |
| **Zero-Shot VLM** (`ScienceQA-IMG 64` + `MMMU-Val 60`) | 124 | 71.77% | **79.03%** | **+7.26 pp** (`10W-1L`, `p=0.012`, `e=35.92`, zero VLM training data) |
| **`<|eom|>` Probe-SD WCP** (`GPQA-4096`, `alpha=0.10`) | 198 | 88.00% raw | **93.02%** sel. | `86.0%` accept rate, `94.0%` empirical test coverage |
| **Merged-bf16 vLLM Serving** (96 TheoremQA) | 96 | `73,794` tok (`20.27s`) | **`40,146` tok (`19.43s`)** | **-45.60% tokens** and **1.043x** end-to-end wall-clock speedup |

All training data cleared our 40+ split (`57,839`-item) 5.5-layer firewall (`0/0/0` leaks). Verification: `50/50` formal property invariants + `108/108` official Halo 1.3.0 container CPU/convention tests passing; `v14C_wise85_r64` companion achieves `75.73%` Frontier-14 and `73.43%` Grand-20 with `0/20` statistically significant dips below Base (`p<0.05`).

## Reproduce & Evaluate

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/ft_meta/reproduce_champion.py --work_dir /tmp/repro_v14 --stage_datasets v8_curated_clean.jsonl v9_cf_fork_sdpo_clean.jsonl v10_0_cegis_cotrain_curated_clean.jsonl v13_0_wave2_frontier_curated_clean.jsonl v14B_deadzone_dapo_clean.jsonl --stage_configs examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-v8-4tier-press-drgrpo.yaml examples/distillation/muse_glimmer/self-distill-muse-glimmer-30b-v9-cf-fork-sdpo.yaml examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-v8-4tier-press-drgrpo.yaml examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-v13-champion.yaml examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-v14-deadzone.yaml --target_rank 64
python scripts/ft_meta/eval_frontier_2026_vllm.py --model_name_or_path meta-models/Muse-Glimmer-30B --model_revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --adapter_path <ADAPTER_DIR_OR_HF_REPO> --compare_base --seeds 42,137,2026 --output_json /tmp/frontier_2026_eval.json
```

## Builds On & Limitations

Built on White Circle Halo (`d1828363`), `meta-models/Muse-Glimmer-30B`, MiniMax-M4, Iso-CTS (`arXiv:2502.04959`), WiSE-FT, ThinkPrune, Dr. GRPO, DAPO, Probe-SD, Tibshirani WCP, Tufa Labs notes, and `arah v1.3.3` (offline CPU audit only). Limitations: single training seed (`42`) and greedy primary eval; `v14C_full100` shows `-3.32 pp` on `IFEval-541` (`87.62%` vs `90.94%`, vs `89.46%` `p=0.23` on `v14C_wise85`) and `-1.00/-1.60 pp` non-significant variance on `MMLU-Pro`; post-cutoff Olympiad gains at `4096t` reflect both capability and cleaner closure; live 60-item White Circle audit (`840` checks) passed `100%` on `IFEval-Stress` and `BigCodeBench-Fresh` with `0` fabricated citations, while flagging `11` explicitly requested `\boxed{}` science/math outputs.

## Acknowledgment

- Rules read and accepted by: `@Hazqeel09`, 2026-12-09
