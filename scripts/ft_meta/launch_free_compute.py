#!/usr/bin/env python
"""Zero-Modal-overage cloud GPU launcher for v8 -> v13 Muse-Glimmer-30B runs on HuggingFace Jobs (1x h200 141 GB,
150 free credits) and NVIDIA Brev Docker VMs ($100 free credits) using Halo's official ECR 1.3.0 images."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
HALO_BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"


def build_hf_job_spec(
    *,
    recipe_path: str,
    script_kind: str,
    repo_url: str,
    branch: str,
    bucket_source: str,
    flavor: str = "h200",
    timeout: str = "2h",
    job_name: str = "halo-muse-v8",
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Build a reproducible HuggingFace Jobs specification mounting the user's private checkout inside Halo 1.3.0."""
    script_map = {
        "offline_grpo": "scripts/training/grpo/offline.py",
        "self_distill": "scripts/training/distillation/self_distill.py",
        "online_grpo": "scripts/training/grpo/online.py",
        "sft": "scripts/training/sft.py",
    }
    if script_kind not in script_map:
        raise ValueError(f"Unknown script_kind {script_kind!r}; choose from {sorted(script_map)}")
    image = HALO_BLACKWELL_IMAGE if "rtx-pro-6000" in flavor or "b200" in flavor else HALO_HOPPER_IMAGE
    train_script = script_map[script_kind]
    cli_tail = " ".join(extra_args or [])
    shell_cmd = (
        f"set -euo pipefail && "
        f"rm -rf /tmp/halo-work && git clone --depth 1 --branch {branch} {repo_url} /tmp/halo-work && "
        f"cd /tmp/halo-work && "
        f"PYTHONPATH=/tmp/halo-work PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
        f"python {train_script} {recipe_path} {cli_tail}".strip()
    )
    return {
        "image": image,
        "flavor": flavor,
        "timeout": timeout,
        "name": job_name,
        "command": ["bash", "-lc", shell_cmd],
        "env": {
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/outputs/hf",
            "HALO_IN_CONTAINER": "1",
        },
        "bucket_source": bucket_source,
    }


def submit_hf_job(spec: dict[str, Any], *, dry_run: bool = True) -> dict[str, Any]:
    """Submit a prepared HF Jobs spec (or return the validated dry-run payload without spending credits)."""
    if dry_run:
        return {"dry_run": True, "spec": spec}
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN env var with job.write permission is required to submit HuggingFace Jobs.")
    try:
        from huggingface_hub import Volume, run_job  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError("Install huggingface_hub>=1.8.0 to submit HuggingFace Jobs.") from exc
    job = run_job(
        image=spec["image"],
        command=spec["command"],
        flavor=spec["flavor"],
        timeout=spec["timeout"],
        name=spec["name"],
        env=spec["env"],
        secrets={"HF_TOKEN": hf_token},
        volumes=[Volume(type="bucket", source=spec["bucket_source"], mount_path="/outputs")],
    )
    return {"dry_run": False, "job_id": job.id, "job_url": job.url}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build or submit zero-Modal-overage HF Jobs runs for Muse-Glimmer-30B.")
    p.add_argument("--recipe_path", required=True)
    p.add_argument(
        "--script_kind", default="offline_grpo", choices=["offline_grpo", "self_distill", "online_grpo", "sft"]
    )
    p.add_argument("--repo_url", default="https://github.com/Hazqeel09/halo-private.git")
    p.add_argument("--branch", default="work")
    p.add_argument("--bucket_source", default="Hazqeel09/halo-runs")
    p.add_argument("--flavor", default="h200")
    p.add_argument("--timeout", default="2h")
    p.add_argument("--job_name", default="halo-muse-v8")
    p.add_argument("--submit", action="store_true", help="Actually submit to HF Jobs (default is dry-run).")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    spec = build_hf_job_spec(
        recipe_path=args.recipe_path,
        script_kind=args.script_kind,
        repo_url=args.repo_url,
        branch=args.branch,
        bucket_source=args.bucket_source,
        flavor=args.flavor,
        timeout=args.timeout,
        job_name=args.job_name,
    )
    res = submit_hf_job(spec, dry_run=not args.submit)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
