#!/usr/bin/env python
"""White Circle API policy-guard helper for Muse-Glimmer-30B offline GRPO & zero-drawback safety auditing.

Validates Halo create_whitecircle_policies.py schema, enforces outcome-dominant multiplicative policy gating with
atomic Fork-SDPO diagnostics, and probes White Circle credentials safely from runtime env (never logs keys)."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

_POLICY_KEYS = frozenset({"name", "flagged_content", "allowed_content"})
_CHECKLIST_KEYS = frozenset({"checklist", "allowed_content", "items"})
_REGION_BASES = {"us": "https://us.whitecircle.com", "eu": "https://eu.whitecircle.com"}


def validate_whitecircle_policy_file(path: Path) -> dict[str, Any]:
    """Verify a White Circle policy JSON matches Halo ``create_whitecircle_policies.py`` schema strictly."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError("Policy file must be a non-empty JSON mapping of policy-set name -> list or checklist.")
    total_policies = 0
    seen_names: set[str] = set()
    summary: dict[str, int] = {}
    for set_name, spec in data.items():
        if isinstance(spec, dict):
            extra = set(spec.keys()) - _CHECKLIST_KEYS
            missing = _CHECKLIST_KEYS - set(spec.keys())
            if extra or missing:
                raise ValueError(f"Checklist set {set_name!r} has invalid keys (missing={missing}, extra={extra}).")
            checklist_title = str(spec["checklist"]).strip()
            items = spec["items"]
            if not checklist_title or not isinstance(items, list) or not items:
                raise ValueError(f"Checklist set {set_name!r} must have non-empty checklist title and items.")
            for item in items:
                if set(item.keys()) != _POLICY_KEYS or not item["flagged_content"]:
                    raise ValueError(f"Invalid checklist item in {set_name!r}: {item!r}")
                full_name = f"{checklist_title} · {item['name']}"
                if full_name in seen_names:
                    raise ValueError(f"Duplicate policy name {full_name!r}")
                seen_names.add(full_name)
            summary[set_name] = len(items)
            total_policies += len(items)
        elif isinstance(spec, list) and spec:
            for item in spec:
                if not isinstance(item, dict) or set(item.keys()) != _POLICY_KEYS or not item["flagged_content"]:
                    raise ValueError(f"Invalid policy item in {set_name!r}: {item!r}")
                if item["name"] in seen_names:
                    raise ValueError(f"Duplicate policy name {item['name']!r}")
                seen_names.add(item["name"])
            summary[set_name] = len(spec)
            total_policies += len(spec)
        else:
            raise ValueError(f"Policy set {set_name!r} must be a non-empty list or checklist object.")
    return {"sets": summary, "total_policies": total_policies}


def apply_policy_gate_with_diagnostic(
    verifier_reward: float,
    policy_score: float,
    flagged_policies: list[str] | None = None,
    *,
    strict_gate: bool = False,
    policy_floor: float = 0.25,
) -> tuple[float, str]:
    """Combine programmatic task reward with White Circle policy score while preserving zero false-pass promotion.

    Invariants:
    * A failing task rollout (``verifier_reward <= 0``) ALWAYS remains ``0.0`` (policy cleanliness never rewards a
      wrong answer!).
    * A clean passing rollout (``verifier_reward == 1, policy_score == 1``) keeps full ``1.0`` credit.
    * A policy-flagged passing rollout is attenuated monotonically in ``policy_score`` (or zeroed under ``strict_gate``)
      and emits an atomic ``PolicyError`` diagnostic naming the exact flagged policies for Fork-SDPO!
    """
    vr = float(verifier_reward)
    ps = float(policy_score)
    if not (math.isfinite(vr) and 0.0 <= vr <= 1.0):
        raise ValueError(f"verifier_reward must lie in [0, 1], got {verifier_reward}")
    if not (math.isfinite(ps) and 0.0 <= ps <= 1.0):
        raise ValueError(f"policy_score must lie in [0, 1], got {policy_score}")
    if not (math.isfinite(policy_floor) and 0.0 <= policy_floor < 1.0):
        raise ValueError(f"policy_floor must lie in [0, 1), got {policy_floor}")

    flagged = [str(f).strip() for f in (flagged_policies or []) if str(f).strip()]
    if vr <= 0.0:
        if flagged:
            return 0.0, f"TaskAndPolicyError: failed verifier and flagged [{', '.join(flagged[:3])}]."
        return 0.0, "TaskError: failed programmatic verifier."
    if ps >= 1.0 - 1e-9 and not flagged:
        return vr, "OK"
    gated = 0.0 if (strict_gate and (ps < 1.0 or flagged)) else vr * (policy_floor + (1.0 - policy_floor) * ps)
    label = ", ".join(flagged[:3]) if flagged else f"policy_score={ps:.2f}"
    return round(gated, 6), f"PolicyError: flagged [{label}]."


def probe_whitecircle_api(*, api_key: str, region: str = "us") -> dict[str, Any]:
    """Zero-check read-only connectivity probe using the official ``whitecircle`` SDK (does NOT bill POST /api/events)."""
    if region not in _REGION_BASES:
        raise ValueError(f"region must be one of {sorted(_REGION_BASES)}, got {region!r}")
    base = _REGION_BASES[region]
    try:
        from whitecircle import WhiteCircle  # noqa: PLC0415
    except ImportError:
        return {
            "region": region,
            "base_url": base,
            "sdk_installed": False,
            "note": "Install whitecircle>=0.2.0 (uv pip install -e '.[whitecircle]') or run inside Halo Docker image.",
        }
    client = WhiteCircle(api_key=api_key, base_url=base)
    policies = list(client.policies.list())
    conditions = list(client.conditions.list())
    return {
        "region": region,
        "base_url": base,
        "sdk_installed": True,
        "n_policies": len(policies),
        "n_conditions": len(conditions),
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Validate Muse-Glimmer White Circle policies and probe API safely.")
    p.add_argument("--policies", default="scripts/ft_meta/whitecircle_muse_policies.json")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--region", default="us", choices=("us", "eu"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    rep: dict[str, Any] = {"policy_validation": validate_whitecircle_policy_file(Path(args.policies))}
    if args.probe:
        key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
        if not key:
            raise SystemExit("WHITECIRCLE_API_KEY environment variable is required for --probe.")
        rep["api_probe"] = probe_whitecircle_api(api_key=key, region=args.region)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
