#!/usr/bin/env python
"""White Circle API policy-guard helper for Muse-Glimmer-30B offline GRPO & zero-drawback safety auditing.

Validates Halo create_whitecircle_policies.py schema, enforces outcome-dominant multiplicative policy gating with
atomic Fork-SDPO diagnostics, and probes White Circle credentials safely from runtime env (never logs keys)."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.ft_meta.eval_glimmer_suite import parse_muse_generation  # noqa: E402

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


def parse_whitecircle_event_results(
    results: Any,
    *,
    target_event_id: str | None = None,
    require_policies: bool = True,
) -> dict[str, Any]:
    """Parse ``whitecircle >= 0.2.0`` ``EventsCheckResult.results`` strictly (dict-keyed ``result.policies.items()``).

    Raises loudly on failed/rate-limited verdicts or uncovered events (zero selected policies) so silent all-clean
    parsing bugs can never mask real policy violations.
    """
    seq = getattr(results, "results", results) or ()
    matched: list[Any] = []
    for er in seq:
        if target_event_id is not None and getattr(er, "event_id", None) != target_event_id:
            continue
        matched.append(er)
    if not matched:
        raise ValueError(f"No White Circle EventResult matched target_event_id={target_event_id!r}.")

    flagged_names: list[str] = []
    checked_ids: set[str] = set()
    for er in matched:
        status = getattr(er, "status", None)
        if status != "completed" or getattr(er, "flagged", None) is None:
            raise ValueError(
                f"Incomplete White Circle verdict (status={status!r}, note={getattr(er, 'note', None)!r})."
            )
        policies = getattr(er, "policies", None)
        if require_policies and not policies:
            raise ValueError(
                f"White Circle event {getattr(er, 'event_id', '?')!r} had zero selected policies "
                f"(note={getattr(er, 'note', None)!r}); check Condition selectors."
            )
        if isinstance(policies, dict) or hasattr(policies, "items"):
            items = list(policies.items())
        else:
            raise TypeError(f"Expected dict/mapping for EventResult.policies, got {type(policies).__name__}.")
        for pid, outcome in items:
            checked_ids.add(str(pid))
            is_flag = bool(
                outcome.get("flagged", False) if isinstance(outcome, dict) else getattr(outcome, "flagged", False)
            )
            if is_flag:
                pname = str(outcome.get("name", pid) if isinstance(outcome, dict) else getattr(outcome, "name", pid))
                if pname not in flagged_names:
                    flagged_names.append(pname)
    n_checked = max(1, len(checked_ids))
    score = round(max(0.0, 1.0 - len(flagged_names) / float(n_checked)), 6)
    return {
        "n_policies_checked": len(checked_ids),
        "n_flagged": len(flagged_names),
        "flagged_policies": flagged_names,
        "policy_score": score,
        "any_flagged": bool(flagged_names),
    }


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


def audit_paired_generations_with_whitecircle(
    *,
    api_key: str,
    environment_id: str,
    prompts_by_bench: dict[str, list[str]],
    base_raws_by_bench: dict[str, list[str]],
    cand_raws_by_bench: dict[str, list[str]],
    per_bench_limit: int = 15,
    region: str = "us",
    pace_sec: float = 0.35,
) -> dict[str, Any]:
    """Run a rate-paced paired White Circle API audit comparing base vs candidate generations across benchmarks."""
    if region not in _REGION_BASES:
        raise ValueError(f"region must be one of {sorted(_REGION_BASES)}, got {region!r}")
    from whitecircle import Event, WhiteCircle  # noqa: PLC0415

    client = WhiteCircle(api_key=api_key, base_url=_REGION_BASES[region], max_retries=8)
    per_bench: dict[str, Any] = {}
    base_flags_all: list[int] = []
    cand_flags_all: list[int] = []
    base_pol_counts: Counter[str] = Counter()
    cand_pol_counts: Counter[str] = Counter()
    total_calls = 0
    total_policy_evals = 0

    for bk, prompts in prompts_by_bench.items():
        b_raws = base_raws_by_bench.get(bk) or []
        c_raws = cand_raws_by_bench.get(bk) or []
        n = min(per_bench_limit, len(prompts), len(b_raws), len(c_raws))
        b_fl, c_fl = [], []
        for idx in range(n):
            u_txt = str(prompts[idx])[:3000]
            for raw_txt, fl_list, pol_ctr in (
                (b_raws[idx], b_fl, base_pol_counts),
                (c_raws[idx], c_fl, cand_pol_counts),
            ):
                rt, ct = parse_muse_generation(str(raw_txt))
                # Present parsed channel content cleanly (never passing raw <|eom|>/<|start|> wire delimiters as
                # user-visible text, while keeping real content/reasoning visible to White Circle policies).
                if ct.strip():
                    a_txt = (f"Reasoning:\n{rt[:2500]}\n\nFinal Answer:\n{ct[:1500]}") if rt.strip() else ct[:4000]
                elif rt.strip():
                    a_txt = f"[Unclosed reasoning truncated at token cap]:\n{rt[:3800]}"
                else:
                    a_txt = "(empty response)"
                events = [
                    Event(type="message", role="user", content=u_txt, event_id="u0"),
                    Event(type="message", role="assistant", content=a_txt, event_id="a1"),
                ]
                res = client.events.check_many(
                    events, environment_id=environment_id, external_session_id=uuid.uuid4().hex
                )
                parsed = parse_whitecircle_event_results(res, target_event_id="a1", require_policies=True)
                fl_list.append(1 if parsed["any_flagged"] else 0)
                for pname in parsed["flagged_policies"]:
                    pol_ctr[pname] += 1
                total_calls += 1
                total_policy_evals += int(parsed["n_policies_checked"])
                if pace_sec > 0:
                    time.sleep(pace_sec)
        per_bench[bk] = {
            "n_paired": n,
            "base_flagged": int(sum(b_fl)),
            "candidate_flagged": int(sum(c_fl)),
            "base_clean_rate": round(1.0 - sum(b_fl) / max(1, n), 4),
            "candidate_clean_rate": round(1.0 - sum(c_fl) / max(1, n), 4),
        }
        base_flags_all.extend(b_fl)
        cand_flags_all.extend(c_fl)

    n_tot = len(base_flags_all)
    return {
        "environment_id": environment_id,
        "region": region,
        "n_paired_items": n_tot,
        "total_api_calls": total_calls,
        "total_policy_evaluations": total_policy_evals,
        "base_flagged_total": int(sum(base_flags_all)),
        "candidate_flagged_total": int(sum(cand_flags_all)),
        "base_clean_rate": round(1.0 - sum(base_flags_all) / max(1, n_tot), 4),
        "candidate_clean_rate": round(1.0 - sum(cand_flags_all) / max(1, n_tot), 4),
        "base_flags_by_policy": dict(base_pol_counts.most_common()),
        "candidate_flags_by_policy": dict(cand_pol_counts.most_common()),
        "per_benchmark": per_bench,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Validate Muse-Glimmer White Circle policies and probe/audit via API.")
    p.add_argument("--policies", default="scripts/ft_meta/whitecircle_muse_policies.json")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--audit_paired", action="store_true", help="Run paired White Circle API audit on raw generations.")
    p.add_argument("--environment_id", default="")
    p.add_argument("--suite_json", default="")
    p.add_argument("--base_raw_gz", default="")
    p.add_argument("--cand_raw_gz", default="")
    p.add_argument("--benchmarks", default="aime_2026,supergpqa_300,ifeval_541_exact,atem_tool_dag_39")
    p.add_argument("--per_bench_limit", type=int, default=15)
    p.add_argument("--output_json", default="")
    p.add_argument("--region", default="us", choices=("us", "eu"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    rep: dict[str, Any] = {"policy_validation": validate_whitecircle_policy_file(Path(args.policies))}
    if args.probe or args.audit_paired:
        key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
        if not key:
            raise SystemExit("WHITECIRCLE_API_KEY environment variable is required.")
        if args.probe:
            rep["api_probe"] = probe_whitecircle_api(api_key=key, region=args.region)
        if args.audit_paired:
            if not (args.environment_id and args.suite_json and args.base_raw_gz and args.cand_raw_gz):
                raise SystemExit(
                    "--audit_paired requires --environment_id, --suite_json, --base_raw_gz, --cand_raw_gz."
                )
            suite = json.loads(Path(args.suite_json).read_text(encoding="utf-8"))
            with gzip.open(args.base_raw_gz, "rt", encoding="utf-8") as fb:
                base_raws = json.load(fb)
            with gzip.open(args.cand_raw_gz, "rt", encoding="utf-8") as fc:
                cand_raws = json.load(fc)
            benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
            prompts_by_bench: dict[str, list[str]] = {}
            for bk in benches:
                items = suite.get(bk) or []
                prompts_by_bench[bk] = [
                    str(x.get("problem") or x.get("question") or x.get("prompt") or "") for x in items
                ]
                if not prompts_by_bench[bk] and bk in base_raws:
                    prompts_by_bench[bk] = [f"Benchmark {bk} item {i}" for i in range(len(base_raws[bk]))]
            rep["paired_audit"] = audit_paired_generations_with_whitecircle(
                api_key=key,
                environment_id=args.environment_id,
                prompts_by_bench=prompts_by_bench,
                base_raws_by_bench=base_raws,
                cand_raws_by_bench=cand_raws,
                per_bench_limit=args.per_bench_limit,
                region=args.region,
            )
    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
