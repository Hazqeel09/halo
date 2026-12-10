#!/usr/bin/env python
"""Single-command, zero-placeholder end-to-end reproduction driver for the Halo Muse-Glimmer-30B ft-meta champion:
pins git SHA & base rev, runs multi-stage RLVR / CF-Fork-SDPO training from base with intermediate adapter merges,
and composes the final stock-PEFT r=64 adapter onto base via float64 SVD."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

BASE_MODEL_ID = "meta-models/Muse-Glimmer-30B"
BASE_MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _provenance(repo: Path) -> dict[str, Any]:
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    diff = subprocess.check_output(["git", "-C", str(repo), "diff"], text=True)
    return {
        "git_sha": sha,
        "git_dirty": bool(diff.strip()),
        "git_diff_sha256": hashlib.sha256(diff.encode("utf-8")).hexdigest(),
        "base_model_id": BASE_MODEL_ID,
        "base_model_rev": BASE_MODEL_REV,
    }


def _resolve_dataset_ref(raw: str) -> str:
    """Keep HuggingFace dataset IDs intact while resolving existing local paths cleanly."""
    p = Path(raw)
    return str(p.resolve()) if p.exists() else raw


def build_reproduction_plan(
    *,
    repo: Path,
    work_dir: Path,
    stage_datasets: list[str | Path],
    stage_configs: list[Path],
    target_rank: int = 64,
    topology: str = "sequential",
    adapter_weights: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Construct the exact ordered, zero-placeholder reproduction stages from stock Muse-Glimmer-30B base.

    ``topology='sequential'`` chains each stage through an intermediate merged model; ``topology='parallel'`` trains
    every track clean-slate directly on ``BASE_MODEL_ID`` (zero intermediate 56 GB disk merges) and composes them in
    one final float64 SVD step onto base.
    """
    if len(stage_datasets) != len(stage_configs) or not stage_datasets:
        raise ValueError("stage_datasets and stage_configs must be non-empty lists of equal length.")
    if target_rank < 1:
        raise ValueError(f"target_rank must be >= 1, got {target_rank}")
    if topology not in ("sequential", "parallel"):
        raise ValueError(f"topology must be 'sequential' or 'parallel', got {topology!r}")
    weights = [1.0] * len(stage_datasets) if adapter_weights is None else [float(w) for w in adapter_weights]
    if len(weights) != len(stage_datasets) or any(w <= 0.0 for w in weights):
        raise ValueError(f"adapter_weights must have length {len(stage_datasets)} with positive values, got {weights}")

    steps: list[dict[str, Any]] = []
    prev_model = BASE_MODEL_ID
    prior_adapters: list[str] = []
    for idx, (ds_path, cfg_path) in enumerate(zip(stage_datasets, stage_configs, strict=True), start=1):
        stage_out = work_dir / f"stage_{idx}"
        is_distill = "distill" in cfg_path.name.lower() or "sdpo" in cfg_path.name.lower()
        train_script = (
            repo / "scripts/training/distillation/self_distill.py"
            if is_distill
            else repo / "scripts/training/grpo/offline.py"
        )
        stage_base = BASE_MODEL_ID if topology == "parallel" else prev_model
        merged_out = None if topology == "parallel" else str(work_dir / f"merged_after_stage_{idx}")
        steps.append(
            {
                "stage": idx,
                "kind": "self_distill" if is_distill else "offline_grpo",
                "topology": topology,
                "train_script": str(train_script),
                "config": str(cfg_path),
                "dataset": str(ds_path),
                "model_name_or_path": stage_base,
                "output_dir": str(stage_out),
                "merged_output_dir": merged_out,
            }
        )
        prior_adapters.append(str(stage_out))
        if merged_out is not None:
            prev_model = merged_out
    steps.append(
        {
            "stage": len(stage_datasets) + 1,
            "kind": "svd_compose_on_base",
            "topology": topology,
            "adapters": prior_adapters,
            "weights": weights,
            "target_rank": int(target_rank),
            "output_dir": str(work_dir / f"champion_composed_on_base_r{int(target_rank)}"),
        }
    )
    return steps


def _resolve_latest_ckpt(stage_dir: Path) -> Path:
    ckpts = sorted(stage_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    return ckpts[-1] if ckpts else stage_dir


def _merge_adapter_into_model(base_or_prev: str, adapter_dir: Path, out_dir: Path) -> None:
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

    kw = {"revision": BASE_MODEL_REV} if base_or_prev == BASE_MODEL_ID else {}
    tok = AutoTokenizer.from_pretrained(base_or_prev, **kw)
    mdl = AutoModelForImageTextToText.from_pretrained(base_or_prev, dtype=torch.bfloat16, device_map="auto", **kw)
    mdl = PeftModel.from_pretrained(mdl, str(adapter_dir)).merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    mdl.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(str(out_dir))
    del mdl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="End-to-end zero-placeholder Halo ft-meta champion reproduction driver.")
    p.add_argument("--work_dir", required=True, help="Output directory for checkpoints, merges, and receipts.")
    p.add_argument("--stage_datasets", nargs="+", required=True, help="Ordered verified JSONL datasets per stage.")
    p.add_argument("--stage_configs", nargs="+", required=True, help="Ordered Halo YAML configs per stage.")
    p.add_argument("--target_rank", type=int, default=64, help="Final SVD composed stock-PEFT LoRA rank on base.")
    p.add_argument(
        "--topology",
        choices=("sequential", "parallel"),
        default="sequential",
        help="'sequential' chains stages via merged checkpoints; 'parallel' trains every track directly on base.",
    )
    p.add_argument(
        "--adapter_weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional per-stage merge weights for final SVD composition (defaults to 1.0 per stage).",
    )
    p.add_argument("--dry_run", action="store_true", help="Print & emit verified execution plan without running GPUs.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    repo = _repo_root()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    prov = _provenance(repo)
    plan = build_reproduction_plan(
        repo=repo,
        work_dir=work_dir,
        stage_datasets=[_resolve_dataset_ref(p) for p in args.stage_datasets],
        stage_configs=[Path(p).resolve() for p in args.stage_configs],
        target_rank=args.target_rank,
        topology=args.topology,
        adapter_weights=args.adapter_weights,
    )
    manifest = {"provenance": prov, "plan": plan}
    (work_dir / "reproduction_plan.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    if args.dry_run:
        return 0

    from scripts.ft_meta.fisher_epistasis_merge import fisher_pareto_merge_lora  # noqa: PLC0415

    resolved_adapters: list[Path] = []
    train_steps = [s for s in plan if s["kind"] in ("offline_grpo", "self_distill")]
    for idx, step in enumerate(train_steps):
        cfg = yaml.safe_load(Path(step["config"]).read_text(encoding="utf-8"))
        cfg["model_name_or_path"] = step["model_name_or_path"]
        if step["model_name_or_path"] != BASE_MODEL_ID:
            cfg.pop("model_revision", None)
        cfg["dataset"] = [step["dataset"]] if step["kind"] == "offline_grpo" else step["dataset"]
        cfg["output_dir"] = step["output_dir"]
        mat_cfg = work_dir / f"stage_{step['stage']}_materialized.yaml"
        mat_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{repo}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(repo)
        subprocess.run([sys.executable, step["train_script"], str(mat_cfg)], cwd=str(repo), env=env, check=True)
        ckpt = _resolve_latest_ckpt(Path(step["output_dir"]))
        resolved_adapters.append(ckpt)
        if idx + 1 < len(train_steps) and step.get("merged_output_dir"):
            _merge_adapter_into_model(step["model_name_or_path"], ckpt, Path(step["merged_output_dir"]))

    compose_step = plan[-1]
    cinfo = fisher_pareto_merge_lora(
        resolved_adapters,
        list(compose_step.get("weights") or [1.0] * len(resolved_adapters)),
        Path(compose_step["output_dir"]),
        target_rank=int(compose_step["target_rank"]),
    )
    (work_dir / "reproduction_compose_report.json").write_text(json.dumps(cinfo, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
