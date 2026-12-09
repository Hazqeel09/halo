# Submission

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B` (`1297fd7dfeac4598948a5d15886968435c81c2b7`, Apache-2.0)
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `modal`, `white-circle`, `openrouter`, `firecrawl`
- Team lead: `@Hazqeel09`
- Branch of the public fork that holds the final code: `work`

## What changed and why

Across an empirically falsified, 13-version (`v1 -> v13`) closed-loop campaign on `meta-models/Muse-Glimmer-30B`, we built a production-ready post-training stack inside Halo (**`0` new dependencies** in `pyproject.toml`, **`45/45` formal property invariants**, 100% stock PEFT / vLLM `--enable-lora` servable 728-tensor `r=64` adapter on base):

1. **Halo Core RLVR & Distillation Extensions** (`halo/configs/{grpo_offline,distillation}.py`, `halo/trainers/grpo/objective/{confounder_advantages,offline_loss}.py`, `halo/trainers/grpo/offline/{group_rows,offline_rules,trainer}.py`, `halo/trainers/distillation/{divergences,martingale_governor,opd_term,sdpg,self_distillation}.py`):
   - **Exact Single-SVD LOO-PRESS NNLS-Ridge Chamberlain Debiasing:** Fixes the RLVR truncation sign-inversion discovered in `v5` (where unconstrained fixed effects rewarded verbose failures) via active-set non-negative ridge (`beta >= 0`) with closed-form leave-one-out PRESS alpha selection.
   - **Domain-Stratified Std-Free Beta-Binomial EB-Dr.GRPO + Homogeneous Collapse Guard:** Computes shrinkage strictly per `(domain, effort)` stratum without standard-deviation scaling (`james_stein_std_free=true`) and guards degenerate homogeneous batches against runaway negative pushes.
   - **MiniMax-M4 Effort-Decayed Quantile Length & Turn Shaping (`Eqs. 26-31`) + Outcome-Dominant Conciseness:** Decays conciseness pressure smoothly from `low` to `xhigh` effort (`effort_quantile_k0`, `rho=0.25`) while preserving strict pass-over-fail dominance, post-tokenization token-mass conservation, negative EOS/channel-close protection, and vectorized top-20% fork-entropy credit (`fork_entropy_boost=1.5`).
   - **Fork-Shielded Reverse-KL Self-Distillation + Ville-Valid Conformal Martingale Governor + Staged-Horizon Sampled-Token MOPD CISPO (`Eqs. 32-34`):** Enables counterfactual hint distillation (`v9`) and multi-teacher consolidation (`v12B`) without 202K-vocab logit materialization.

2. **35-Split Zero-Contamination Corpus & Scale-Out-Then-Scale-In Composition** (`scripts/ft_meta/`):
   - Crawled `41,492` unique web/PDF technical sources (`50,815/51,000` Tavily + 100% Firecrawl credits) and compiled **`21,858` MiniMill-verified, 35-split (`55,639` sealed items) zero-contamination RLVR items** across 8 domains (Olympiad math, PhD science, engineering circuits, systems code, non-STEM analytical, 25/25 full IFEval, 4K NoPE DeepSearch, and multi-step ATEM tool DAGs), ordered by `arah v1.3.3` curriculum geometry (`0` Halo dependency).
   - Scaled out `4` domain `r=16` specialists (`v12`), estimated true 3-Way `iRoPE/NoPE + DFlash-Tap + VLM` Diagonal Fisher (`35` text + `16` `ScienceQA-IMG` val probes), ran exact Boolean Walsh-Hadamard epistasis across all `2^4 = 16` **Anchor-Preserving (`anchor_index=0`)** Fisher-protected merges (`v12A_1111_fisher4` achieved 7/7 Dev-Val dominance, `+12.8 pp` ATEM lift), consolidated via Staged-Horizon MOPD (`v12B`) into `v12_tri_pareto_r64`, and ran final Wave-2 Frontier RLVR (`v13_0_wave2_frontier`, `198` 35-split-clean DAPO groups, `92.4%` mixed, composed onto base at `99.53%` SVD energy, SHA256 `4f8e6bf7...`).

## Result

### 1. Primary Unseen 2025-2026 Modern Frontier Suite (`N=2,545` paired items, ZERO prior looks, Stock `vLLM 0.32.0 B=256`, Strict `to=user`)

| Benchmark (Zero-Contamination, Unseen) | `N` | `Base` (`tok`) | `v10_0_cegis` | `v12A_1111` | **`v13_0_wave2_frontier`** (`tok`) | **Delta vs Base** |
|---|---:|---:|---:|---:|---:|---:|
| **`AIME 2026`** *(Feb 2026 — post-cutoff!)* | 30 | `26.67%` (`3685t`) | `66.67%` | `56.67%` | **`63.33%`** (`2525t`) | **`+36.66 pp`** *(e-BH)* |
| **`HMMT Feb 2026`** *(Feb 2026 — post-cutoff!)* | 33 | `24.24%` (`3676t`) | `27.27%` | `36.36%` | **`36.36%`** (`3110t`) | **`+12.12 pp`** |
| **`HMMT Feb 2025`** | 30 | `16.67%` (`3848t`) | `43.33%` | `50.00%` | **`46.67%`** (`3154t`) | **`+30.00 pp`** *(e-BH)* |
| **`BRUMO 2025`** | 30 | `40.00%` (`3080t`) | `53.33%` | `60.00%` | **`56.67%`** (`1887t`) | **`+16.67 pp`** |
| **`TheoremQA-300`** *(Univ STEM theorems)* | 300 | `34.33%` (`1276t`) | `62.67%` | `66.00%` | **`64.67%`** (`506t`) | **`+30.34 pp`** *(e-BH)* |
| **`SuperGPQA-300`** *(13 grad disc., 10-opt)* | 300 | `42.00%` (`1345t`) | `49.00%` | `52.00%` | **`50.00%`** (`285t`) | **`+8.00 pp`** (`4.7x` tok) |
| **`MMLU-Pro-500`** *(ALL 14 disc., 10-opt)* | 500 | `69.00%` (`580t`) | `76.20%` | `75.80%` | **`77.60%`** (`179t`) | **`+8.60 pp`** *(e-BH)* |
| **`BigCodeBench v0.1.4`** *(200 SE tasks)* | 200 | `45.50%` (`863t`) | `52.00%` | `54.50%` | **`54.00%`** (`263t`) | **`+8.50 pp`** (`3.3x` tok) |
| **`EvalPlus MBPP+`** *(80x harder tests)* | 378 | `76.98%` (`668t`) | `78.84%` | `78.84%` | **`79.10%`** (`199t`) | **`+2.12 pp`** (`3.4x` tok) |
| **`EvalPlus HumanEval+`** *(80x harder tests)* | 164 | `87.20%` (`786t`) | `85.37%` | `87.20%` | `86.59%` (`270t`) | `-0.61 pp` (`2.9x` tok) |
| **`Official Full google/IFEval`** *(541/541)* | 541 | `88.91%` (`442t`) | `87.43%` | `86.51%` | `86.69%` (`256t`) | `-2.22 pp` (`0.000` leak) |
| **`ATEM Tool DAG`** *(held-out multi-step)* | 39 | `7.69%` (`1230t`) | `10.26%` | `15.38%` | **`25.64%`** (`354t`) | **`+17.95 pp`** (`8W-1L`) |
| **11-Bench Public Pooled Strict (`N=2,506`)** | 2506 | `64.37%` | `71.39%` | `72.35%` | **`72.31%`** | **`+7.94 pp`** (`p<1e-22`) |
| **12-Bench Complete Pooled Strict (`N=2,545`)** | 2545 | `63.50%` | `70.45%` | `71.47%` | **`71.59%`** | **`+8.09 pp`** (`p<1e-23`) |
| **Bradley-Terry Elo (`arah v1.3.3`, `N=2,545`)** | 2545 | `1369.7` | `1512.2` | `1557.3` | **`1559.1`** | **`+189.4` Elo** |

- **Post-Cutoff Feb 2026 Math (`AIME 2026 + HMMT Feb 2026`, `N=63`):** `25.40% -> 49.21%` (**`+23.81 pp`, `15W-0L`, `p=6.1e-5`, GRAPA `e=2,527`**). `v13_0` significantly beats `v10_0` on `N=2,545` (`+1.14 pp`, `95W-66L`, `p=0.027`) and passes `arah v1.3.3` `cheating_passed=true` & `online e-LOND` promotion (20-perm GRAPA median `5.70e20`, worst-case min `1.71e20`).

### 2. Original 7-Benchmark Dual-Cap, Multimodal VLM Grounding & `<|eom|>` Probe-SD/WCP Certification
- **Original 7-Bench Generous-Cap Pooled Strict (`N=1,566`, `4096t` math/GPQA + `1536t` HE):** `76.18% -> 83.14%` (**`+6.96 pp`, `155W-46L`, `p<1e-14`**): `MATH-500 4096t` `78.00% -> 86.00%`, `GPQA-Diamond 4096t` `45.96% -> 71.72%` (`54W-3L`), `AIME24 4096t` `43.33% -> 76.67%` (`10W-0L`), `AIME25 4096t` `36.67% -> 53.33%`, `HumanEval 1536t` `90.24% -> 95.12%`; Tight-Cap Pooled (`N=1,566`): `69.54% -> 77.91%` (`+8.37 pp`, `e=1.90e17`).
- **Multimodal VLM Zero-Regression Check (`N=124`, stock `vLLM B=64`, ZERO VLM training data):** Pooled strict **`70.16% -> 78.23%` (`+8.06 pp`, `12W-2L`, `p=0.0129`, GRAPA `e=29.46`)** — `ScienceQA-IMG Test (64)`: `87.50% -> 93.75%` (`4W-0L`, `70.7t` vs `148.2t`); `MMMU/MMMU Val 6-STEM (60)`: `51.67% -> 61.67%` (`8W-2L`, `258t` vs `490t`).
- **`<|eom|>` Hidden-State `Probe-SD` + 3-Way Disjoint Tibshirani WCP (`GPQA-198`, `175/198` `<|eom|>` hits):** Held-out `ECE = 0.0710`, `Brier = 0.1437`; at `alpha=0.10`, empirical test coverage **`92.0%`** (`>= 90%`) with **`80.0%` accept rate** and **`90.0%` selective accuracy** (`+26.4 pp` over `63.6%` raw).
- **Power-Aware ABBA Serving & White Circle Audit:** `-32.51%` tokens/solve (`477.8t -> 322.5t` on MATH-500). Live paired White Circle audit (`840` verified policy checks across 7 custom policies): `100.0%` clean on `IFEval`, `0` degenerate loops (vs `2` base), `0` fabricated citations (vs `1` base), `90.0%` vs `93.3%` overall.
- **Negative results disclosed:** `v4` off-policy DeepSeek-R1 RFT SFT collapsed `MATH-500` to `18.6%` (`749.6t` bloat, aborted); `v5` unconstrained Chamberlain rewarded verbose failures until clamped to NNLS `beta >= 0`; `v11` (`HOLD_PARENT`) exposed single-LoRA capacity saturation motivating `v12`'s 4-specialist scale-out.

## Platforms used

| Platform | What Ran & Audited Usage | Calling Code |
|---|---|---|
| **Modal** | `10.9+` logged GPU-hours (`NVIDIA B200` 180 GiB & `RTX PRO 6000`, `halo:blackwell-1.3.0` & `vllm-0.32.0`, Modal Volume v2) for DAPO rollouts, Offline EB-Dr.GRPO & CF-Fork-SDPO training, 4-specialist Fisher merge + MOPD CISPO, 4-arm `N=2,545` Frontier eval (`37.5m`), and batched vLLM VLM + Probe-SD cert (`4.3m`). | `scripts/ft_meta/{vllm_dapo_rollouts,eval_frontier_2026_vllm,fisher_epistasis_merge,reproduce_champion}.py` |
| **White Circle** | Registered `7` custom `Muse-Glimmer` policies (`epistemic_integrity` 5-item checklist + `agentic_safety` 2-item list, env `44c52c56-e653-4978-b460-119a40a341e3`); `770+` live event checks (`5,390+` policy evaluations) including a strict 60-item paired Frontier audit (`840` checks). | `scripts/ft_meta/{whitecircle_policy_guard.py,whitecircle_muse_policies.json}` |
| **OpenRouter** | `9,400+` live API calls (`deepseek/deepseek-v4.1-flash-1017`, `4.78M+` prompt & `1.11M+` completion tokens across logged manifests, `~$1.00` logged manifest spend) compiling `21,858` MiniMill-verified RLVR tasks, atomic CF-SDPO hints, and Layer-5 semantic leak audits. | `scripts/ft_meta/{openrouter_frontier_compiler,mill_verifier_gate}.py` |
| **Firecrawl** (+ Tavily) | Deployed `100%` of Firecrawl credits (`~2,271` calls -> `875` precision STEM/Olympiad/engineering PDFs & FYKOS/Rosalind/Euler problems) paired with `50,815/51,000` Tavily credits (`40,617` markdown docs across 8 domains) harvested locally (`$0` GPU). | `scripts/ft_meta/{crawl_frontier_science,massive_tavily_harvest}.py` |

## How to reproduce

1. **Train multi-stage champion on base (`1x B200`, `28` min final v13 stage):**
   ```bash
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/ft_meta/reproduce_champion.py \
     --work_dir /tmp/repro_v13 \
     --stage_datasets v8_curated_clean.jsonl v9_cf_fork_sdpo_clean.jsonl v10_0_cegis_cotrain_curated_clean.jsonl v13_0_wave2_frontier_curated_clean.jsonl \
     --stage_configs examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-v8-4tier-press-drgrpo.yaml examples/distillation/muse_glimmer/self-distill-muse-glimmer-30b-v9-cf-fork-sdpo.yaml examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-v8-4tier-press-drgrpo.yaml examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-v13-champion.yaml \
     --target_rank 64
   ```
2. **Evaluate on the 2025-2026 Modern Frontier Suite via clean-checkout stock vLLM (`~12-15` min/seed on `1x B200`):**
   ```bash
   python scripts/ft_meta/eval_frontier_2026_vllm.py \
     --model_name_or_path meta-models/Muse-Glimmer-30B --model_revision 1297fd7dfeac4598948a5d15886968435c81c2b7 \
     --adapter_path <ADAPTER_DIR_OR_HF_REPO> --compare_base --seeds 42,137,2026 --output_json /tmp/frontier_2026_eval.json
   ```

## What it builds on

Halo (`d18283633f241412d888c2d9a3c3858698be38bd`), `meta-models/Muse-Glimmer-30B` (Apache-2.0), MiniMax-M4 (Eqs. 26-34, Mill gate), ThinkPrune (arXiv:2504.01296), Dr. GRPO, DAPO, Probe-SD, Tibshirani WCP, Tufa Labs research notes, and offline `arah v1.3.3` statistical auditing (`0` Halo dependency).

## Limits

- **Single training seed & greedy primary sweep:** Training ran on `seed=42` and the 4-arm `N=2,545` Frontier sweep used `T=0.0`; `eval_frontier_2026_vllm.py` supports 3-seed (`42,137,2026`) judge reruns natively.
- **Closure vs. conditional accuracy:** `TheoremQA-300` (`+20.2 pp` conditional strict on closed items), `MMLU-Pro-500` (`+8.60 pp`), `BigCodeBench-200` (`+8.50 pp`), `MBPP+` (`+2.12 pp`), and `GPQA-4096` (`+25.76 pp`) reflect pure capability lift; on `AIME 2026` / `HMMT Feb 2026`, `base` truncated on `73%` of items at `4096t`, so a large portion of the `+23.81 pp` post-cutoff gain comes from `31%` shorter reasoning closing cleanly inside `4096t` while sustaining `86.4%` conditional accuracy on `AIME 2026`.
- **Minor IFEval/HumanEval+ & dynamic LoRA latency trade-offs:** Full `541/541` `IFEval` moved `-2.22 pp` (`88.91% -> 86.69%`, `0.000` leak, `-42%` tokens) and `HumanEval+` `-0.61 pp` (`-66%` tokens); unmerged PEFT LoRA routing reduces raw vLLM tok/s (`1,412` vs `2,566` tok/s) despite `-32.5%` tokens/solve (eliminated by merging adapter weights for serving).
- **Holdout & audit disclosures:** Original 7-bench suite used `23/32` cumulative looks across `v3-v13` (hence our headline uses the zero-prior-look `N=2,506` 2025-2026 Frontier Suite); an early `v9` White Circle scratch script mis-iterated `EventResult.policies` dict keys (fixed with `I44`; reported paired audit uses the strict parser).

## Acknowledgment

- Rules read and accepted by: `@Hazqeel09`, 2026-12-09
