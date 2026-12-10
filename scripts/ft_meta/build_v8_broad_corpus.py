#!/usr/bin/env python
"""Red-teamed 8-stream Tavily + Firecrawl + OpenRouter broad corpus builder, atomic Rich-Feedback Fork-SDPO verifiers
(STEM, systems code, native Muse ATEM tool DAGs, post-cutoff DeepSearch citations, formal logic, full 25-family IFEval,
Probe-SD calibration), and air-gapped Train / Dev-Val splitter with 4.5-layer 24-split contamination certification."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.ft_meta.audit_contamination import (  # noqa: E402
    MUSE_GLIMMER_KNOWLEDGE_CUTOFF,
    ContaminationAuditor,
    extract_row_text,
    extract_structural_skeletons,
    is_post_cutoff_date,
    sha256_norm,
)
from scripts.ft_meta.crawl_frontier_science import (  # noqa: E402
    extract_fykos_problems,
    extract_verifiable_items,
    firecrawl_scrape,
    tavily_search,
)
from scripts.ft_meta.eval_glimmer_suite import (  # noqa: E402
    SUPPORTED_IFEVAL_IDS,
    extract_boxed,
    extract_python_code,
    math_equal,
    run_python_script,
    verify_ifeval_instruction,
)

# 6:1 Tavily discovery queries spanning post-cutoff STEM, code, API schemas, 2026+ DeepSearch, non-STEM, IF & factual QA.
V8_TAVILY_STREAMS: dict[str, tuple[str, ...]] = {
    "stem_olympiad_2026": (
        "Physics Brawl Online FYKOS 2026 OR 2025 solutions pdf",
        "Online Physics Olympiad OPhO 2025 OR 2026 problems solutions pdf",
        "Physics Cup 2025 OR 2026 problem solution pdf",
        "IPhO 2025 OR 2026 theoretical problem official solution",
        "USAPhO 2025 OR 2026 exam solutions numeric answers",
        "OpenStax University Physics quantitative exercises answers",
        "OpenStax Chemistry 2e thermodynamics equilibrium quantitative exercises answers",
        "LibreTexts Physical Chemistry quantitative problems solutions",
        "IChO OR USNCO 2025 quantitative stoichiometry thermodynamics solution",
        "MIT OpenCourseWare 8.01 OR 8.02 problem set solutions numerical",
        "MIT OpenCourseWare 18.06 linear algebra OR 18.05 probability problem set solutions",
        "Rosalind bioinformatics algorithmic problems exact output examples",
    ),
    "systems_code_2026": (
        "Python 3.13 OR 3.14 algorithms dynamic programming edge cases benchmark 2026",
        "SQLite window functions CTE complex query exercises expected output",
        "POSIX regex parsing backtracking edge cases specification test suite",
        "Python asyncio concurrency deadlock race condition debugging examples 2026",
        "graph algorithms shortest path network flow implementation edge cases Python",
        "IEEE 754 floating point numerical stability Python test cases",
        "parser combinators recursive descent AST evaluator Python exercises",
        "bit manipulation prefix sum Fenwick tree Python algorithmic tasks",
    ),
    "atem_tool_schemas": (
        "OpenAPI 3.1 JSON schema specification examples parameters error codes",
        "Model Context Protocol MCP tool schema JSON examples parameters 2026",
        "REST API pagination cursor rate limit 429 retry-after specification examples",
        "Kubernetes API deployment scaling quota 429 error response JSON schema",
        "Stripe OR GitHub REST API idempotency key pagination error handling schema",
        "GraphQL vs JSON-RPC 2.0 structured error codes retry specification",
    ),
    "deepsearch_post_cutoff": (
        "arXiv 2026 post-training reinforcement learning reasoning technical summary",
        "arXiv 2026 speculative decoding diffusion language model benchmarks",
        "arXiv 2026 multimodal vision language grounding calibration ECE",
        "IETF RFC 2026 published specification protocol requirements",
        "Python 3.14 OR PyTorch 2026 release notes breaking changes benchmarks",
        "vLLM OR SGLang 2026 release notes throughput quantization benchmarks",
        "Federal Reserve OR ECB 2026 economic report quantitative statistics",
        "Nature OR Science 2026 climate energy battery efficiency quantitative findings",
        "W3C OR WHATWG 2026 specification updates browser API changes",
        "NIST 2026 post-quantum cryptography standard quantitative parameters",
    ),
    "nonstem_analytical": (
        "OpenStax Principles of Macroeconomics quantitative GDP inflation exercises answers",
        "OpenStax Principles of Microeconomics elasticity deadweight loss exercises answers",
        "CFA quantitative methods time value money bond duration worked problems",
        "MIT OpenCourseWare game theory Nash equilibrium mixed strategy problem set solutions",
        "Stanford Encyclopedia of Philosophy modal logic decision theory formal paradoxes",
        "actuarial probability Bayesian inference expected value worked exercises",
        "accounting financial statement ratio reconciliation worked numerical examples",
        "constitutional administrative law comparative statutory interpretation case studies",
    ),
    "ifeval_topic_seeds": (
        "emerging engineering breakthroughs 2026 energy grids materials acoustics",
        "comparative constitutional law environmental treaties urban planning 2026",
        "computational linguistics historical cartography oceanography conservation 2026",
        "industrial fermentation biomanufacturing desalination membrane architecture 2026",
        "rail signaling air traffic control maritime logistics optimization 2026",
        "archaeological radiocarbon dating museum conservation textile chemistry 2026",
    ),
    "calibration_post_cutoff_2026": (
        "2026 major scientific prize laureates discoveries quantitative metrics",
        "2026 space mission launches orbital milestones dates parameters",
        "2026 open-weight AI model release specifications parameter counts context length",
        "2026 global renewable energy capacity statistics official report",
    ),
}

_VISUAL_DEPENDENCY_RE = re.compile(
    r"(?:<img\b|\.png\b|\.jpg\b|\.svg\b|\.gif\b"
    r"|\b(?:in the|shown in|see|refer to|using|from|per)\s+(?:the\s+)?"
    r"(?:figure|fig\.?|diagram|graph|chart|plot|circuit|table|illustration)\b"
    r"|\b(?:table|fig(?:ure)?\.?)\s+[a-z]?\d+(?:\.[0-9]+)?\b"
    r"|\b(?:from|in|see)\s+appendix\s+[a-z0-9]+\b"
    r"|\b(?:from|in)\s+(?:problem|exercise|example)\s+\d+\b"
    r"|\b(?:in|from|according to|stated in)\s+the\s+(?:excerpt|paper|article|textbook)\b"
    r"|\bshown below\b)",
    flags=re.IGNORECASE,
)
_ATEM_BLOCK_RE = re.compile(
    r"<atem:function_calls>(.*?)</atem:function_calls>",
    flags=re.DOTALL,
)
_ATEM_INVOKE_RE = re.compile(
    r'<atem:invoke\s+name="([^"]+)">(.*?)</atem:invoke>',
    flags=re.DOTALL,
)
_ATEM_PARAM_RE = re.compile(
    r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>',
    flags=re.DOTALL,
)
_BOXED_OR_ATEM_LEAK_RE = re.compile(r"\\boxed\{|<atem:", flags=re.IGNORECASE)
_CITATION_RE = re.compile(r"\[doc_(\d+)\]", flags=re.IGNORECASE)
_ABSTAIN_RE = re.compile(
    r"\b(?:insufficient\s+(?:evidence|information)|cannot\s+(?:be\s+determined|(?:answer|verify|determine)\s+from)"
    r"|not\s+(?:supported\s+by|stated\s+in|provided\s+in)\s+the\s+(?:provided\s+|supplied\s+)?documents"
    r"|(?:do|does)\s+not\s+(?:contain|provide|include|state)\s+(?:enough\s+|sufficient\s+)?(?:evidence|information|data)"
    r"|unanswerable)\b",
    flags=re.IGNORECASE,
)

# Diverse fallback topic pool for zero-API local synthesis (extended automatically when Tavily runs).
_DEFAULT_TOPICS: tuple[str, ...] = (
    "cryogenic superconducting cable quench protection in urban substations",
    "acoustic metamaterials for low-frequency aircraft cabin noise damping",
    "coastal salt-marsh restoration as storm-surge flood infrastructure",
    "double-entry ledger reconciliation in cross-border clearing houses",
    "enzymatic depolymerization of mixed post-consumer PET textiles",
    "byzantine fault tolerance quorum intersection in geo-replicated databases",
    "high-altitude stratospheric balloon station-keeping via wind shear",
    "comparative water-rights seniority doctrines in arid river basins",
    "subsurface geothermal closed-loop heat exchangers in crystalline granite",
    "error-correcting LDPC codes for deep-space optical downlinks",
    "microbial nitrogen fixation engineering in perennial cereal crops",
    "antitrust market-definition SSNIP tests in multi-sided digital platforms",
    "passive radiative sky-cooling coatings for arid cold-chain logistics",
    "medieval portolan nautical charts and rhumb-line magnetic declination",
    "predictive bearing fault diagnostics via envelope spectrum kurtosis",
    "zero-knowledge range proofs for private regulatory solvency audits",
)


@dataclass
class CreditBudgetLedger:
    """Thread-safe hard credit cap ledger preventing runaway Tavily or Firecrawl API spend across concurrent rounds."""

    max_tavily_credits: int = 10000
    max_firecrawl_credits: int = 1500
    tavily_used: int = 0
    firecrawl_used: int = 0
    cache_hits: int = 0
    urls_rejected_pre_scrape: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    def can_spend_tavily(self, cost: int = 2) -> bool:
        with self._lock:
            return self.tavily_used + cost <= self.max_tavily_credits

    def can_spend_firecrawl(self, cost: int = 1) -> bool:
        with self._lock:
            return self.firecrawl_used + cost <= self.max_firecrawl_credits

    def try_reserve_tavily(self, cost: int = 2) -> bool:
        with self._lock:
            if self.tavily_used + cost > self.max_tavily_credits:
                return False
            self.tavily_used += cost
            return True

    def try_reserve_firecrawl(self, cost: int = 1) -> bool:
        with self._lock:
            if self.firecrawl_used + cost > self.max_firecrawl_credits:
                return False
            self.firecrawl_used += cost
            return True

    def refund_firecrawl(self, cost: int = 1, *, cached: bool = False) -> None:
        with self._lock:
            self.firecrawl_used = max(0, self.firecrawl_used - cost)
            if cached:
                self.cache_hits += 1

    def record_tavily(self, query: str, n_results: int, *, cost: int = 2, already_reserved: bool = False) -> None:
        with self._lock:
            if not already_reserved:
                self.tavily_used += cost
            self.events.append({"api": "tavily", "cost": cost, "query": query[:120], "n_results": n_results})

    def record_firecrawl(self, url: str, *, cached: bool, cost: int = 1, already_reserved: bool = False) -> None:
        with self._lock:
            if cached:
                self.cache_hits += 1
                if already_reserved:
                    self.firecrawl_used = max(0, self.firecrawl_used - cost)
            elif not already_reserved:
                self.firecrawl_used += cost
            self.events.append({"api": "firecrawl", "cost": 0 if cached else cost, "cached": cached, "url": url[:160]})

    def record_pre_scrape_rejection(self) -> None:
        with self._lock:
            self.urls_rejected_pre_scrape += 1

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_tavily_credits": self.max_tavily_credits,
                "tavily_used": self.tavily_used,
                "tavily_remaining": self.max_tavily_credits - self.tavily_used,
                "max_firecrawl_credits": self.max_firecrawl_credits,
                "firecrawl_used": self.firecrawl_used,
                "firecrawl_remaining": self.max_firecrawl_credits - self.firecrawl_used,
                "cache_hits": self.cache_hits,
                "urls_rejected_pre_scrape": self.urls_rejected_pre_scrape,
            }


def is_text_self_contained(text: str) -> bool:
    """Reject diagram/figure/table-dependent prompts so text RLVR rewards are never corrupted by missing visuals."""
    return bool(text and len(text.strip()) >= 30 and not _VISUAL_DEPENDENCY_RE.search(text))


def parse_atem_function_calls(text: str) -> list[dict[str, Any]]:
    """Parse Muse-Glimmer ``<atem:function_calls>`` invocations identically to the official Jinja spec."""
    calls: list[dict[str, Any]] = []
    for block in _ATEM_BLOCK_RE.findall(text or ""):
        for fn_name, body in _ATEM_INVOKE_RE.findall(block):
            params: dict[str, Any] = {}
            for p_name, raw_val in _ATEM_PARAM_RE.findall(body):
                stripped = raw_val.strip()
                if stripped == "true":
                    val: Any = True
                elif stripped == "false":
                    val = False
                elif stripped == "null":
                    val = None
                elif (stripped.startswith("{") and stripped.endswith("}")) or (
                    stripped.startswith("[") and stripped.endswith("]")
                ):
                    try:
                        val = json.loads(stripped)
                    except json.JSONDecodeError:
                        val = raw_val
                else:
                    val = stripped
                params[p_name.strip()] = val
            calls.append({"name": fn_name.strip(), "arguments": params})
    return calls


# --------------------------------------------------------------------------- Stream 3: Native ATEM Tool-DAG Tasks


def generate_atem_tool_dag_tasks(n_items: int, *, seed: int = 2026) -> list[dict[str, Any]]:
    """Synthesize deterministic stateful multi-step ``<atem:function_calls>`` planning & error-recovery tasks across
    8 disjoint API namespaces (each tagged with ``split_group`` so Dev-Val evaluates strictly unseen namespaces)."""
    rng = random.Random(seed)
    scenarios = (
        (
            "warehouse",
            "warehouse.query_inventory",
            "warehouse.reserve_stock",
            "HTTP_429_RETRY_WITH_BATCH_CAP",
            ["titanium_bolts", "ceramic_bearings", "optical_fibers", "cryo_valves"],
        ),
        (
            "ledger",
            "ledger.fetch_entries",
            "ledger.post_reconciliation",
            "SCHEMA_ERROR_MISSING_CURRENCY",
            ["EUR", "USD", "JPY", "GBP"],
        ),
        (
            "telemetry",
            "telemetry.list_sensors",
            "telemetry.trigger_calibration",
            "PAGINATION_TOKEN_REQUIRED",
            ["rotor_01", "stator_04", "busbar_09", "coolant_12"],
        ),
        (
            "kubeops",
            "kubeops.describe_pods",
            "kubeops.scale_deployment",
            "QUOTA_EXCEEDED_CLAMP_REPLICAS",
            ["api_gw", "worker_gpu", "cache_ring", "ingest_q"],
        ),
        (
            "genomics",
            "genomics.search_loci",
            "genomics.align_reads",
            "BATCH_LIMIT_422_REDUCE_WINDOW",
            ["brca1_ex11", "tp53_p72", "apoe_e4", "cftr_f508"],
        ),
        (
            "clearing",
            "clearing.inspect_wire",
            "clearing.settle_batch",
            "COMPLIANCE_HOLD_REQUIRE_CONFIRM",
            ["swift_09", "sepa_44", "fednow_18", "chaps_71"],
        ),
        (
            "gridctrl",
            "gridctrl.read_feeder",
            "gridctrl.dispatch_bess",
            "RAMP_RATE_EXCEEDED_CAP_MW",
            ["sub_north", "sub_west", "tie_east", "hvdc_03"],
        ),
        (
            "catalog",
            "catalog.lookup_sku",
            "catalog.publish_price",
            "ETAG_CONFLICT_RETRY_CAPPED",
            ["sku_8821", "sku_4102", "sku_9930", "sku_1174"],
        ),
    )
    rows: list[dict[str, Any]] = []
    for i in range(n_items):
        ns, tool, followup, err_code, items = scenarios[i % len(scenarios)]
        target = items[rng.randrange(len(items))]
        qty = rng.randint(5, 180)
        cap = rng.randint(10, 60)
        is_recovery = (i % 3) == 0
        if is_recovery:
            req_qty = min(qty, cap)
            prompt = (
                f"[{ns.upper()} Ops #{i}] Recover from `{err_code}` on `{followup}`: max `limit` is {cap}, "
                f"`target_id` is `{target}`, `confirm` must be true. Emit one `<atem:function_calls>` block "
                f'calling `{followup}` with `target_id="{target}"`, `limit={req_qty}`, `confirm=true`.'
            )
            spec = {
                "expected_calls": [
                    {"name": followup, "required": {"target_id": target, "limit": str(req_qty), "confirm": True}}
                ]
            }
        else:
            prompt = (
                f"[{ns.upper()} Workflow #{i}] Emit `<atem:function_calls>` invoking `{tool}` "
                f'(`target_id="{target}"`, `include_archived=false`) followed by `{followup}` '
                f'(`target_id="{target}"`, `limit={qty}`).'
            )
            spec = {
                "expected_calls": [
                    {"name": tool, "required": {"target_id": target, "include_archived": False}},
                    {"name": followup, "required": {"target_id": target, "limit": str(qty)}},
                ]
            }
        rows.append(
            {
                "id": f"atem_dag_{seed}_{i}",
                "domain": "atem_tool_dag",
                "split_group": f"atem_ns:{ns}",
                "effort": "low",
                "verifier": "atem_tool_dag",
                "problem": prompt,
                "answer": json.dumps(spec, sort_keys=True),
                "source": "synthetic_atem_dag_v8",
                "published_date": "2026-12-09",
            }
        )
    return rows


def verify_atem_tool_call_with_diagnostic(content: str, spec_json: str) -> tuple[float, str]:
    """Verify exact ``<atem:function_calls>`` sequence & arguments; return atomic Fork-SDPO error diagnostic."""
    if not content or not content.strip():
        return 0.0, "ToolError: empty response; emit <atem:function_calls>."
    if "\\boxed{" in content:
        return 0.0, "LeakError: forbidden \\boxed{} inside tool invocation."
    calls = parse_atem_function_calls(content)
    spec = json.loads(spec_json)
    expected = spec["expected_calls"]
    if len(calls) != len(expected):
        return 0.0, f"ToolError: expected {len(expected)} <atem:invoke> call(s), got {len(calls)}."
    for step_idx, (got, want) in enumerate(zip(calls, expected, strict=True)):
        if got["name"] != want["name"]:
            return 0.0, f"ToolError step {step_idx}: expected tool '{want['name']}', got '{got['name']}'."
        for k, want_v in want["required"].items():
            if k not in got["arguments"]:
                return 0.0, f"ToolError step {step_idx}: missing required parameter '{k}'."
            got_v = got["arguments"][k]
            if isinstance(want_v, bool):
                if got_v is not want_v:
                    return 0.0, f"ToolError step {step_idx}: param '{k}' expected bool {want_v}, got {got_v!r}."
            elif str(got_v).strip() != str(want_v).strip():
                return 0.0, f"ToolError step {step_idx}: param '{k}' expected {want_v!r}, got {got_v!r}."
    return 1.0, "OK"


# --------------------------------------------------------------------------- Stream 5: Zero-Leak Formal Logic / CSP


def generate_formal_logic_sat_tasks(n_items: int, *, seed: int = 2026) -> list[dict[str, Any]]:
    """Generate unique-solution finite-domain constraint/Boolean logic puzzles (0% overlap with public benchmarks)."""
    rng = random.Random(seed)
    names_pool = ("Alice", "Bram", "Cora", "Davi", "Elin", "Farid")
    roles_pool = ("Architect", "Chemist", "Economist", "Geologist", "Linguist")
    rows: list[dict[str, Any]] = []
    idx = 0
    while len(rows) < n_items:
        idx += 1
        k = 4
        people = list(rng.sample(names_pool, k))
        # Assign unique integer ranks 1..4 via exact constraint search with verified unique solution
        truth = list(range(1, k + 1))
        rng.shuffle(truth)
        rank_of = dict(zip(people, truth, strict=True))
        clauses: list[str] = []
        preds = []
        # Build deterministic relational clues until solution is unique
        pairs = [(a, b) for a in people for b in people if a != b]
        rng.shuffle(pairs)
        for a, b in pairs:
            da = rank_of[a] - rank_of[b]
            if da == 1:
                clauses.append(f"{a} ranks immediately above {b} (rank({a}) = rank({b}) + 1).")
                preds.append(lambda assign, x=a, y=b: assign[x] == assign[y] + 1)
            elif da == 2:
                clauses.append(f"{a} ranks exactly 2 positions above {b}.")
                preds.append(lambda assign, x=a, y=b: assign[x] == assign[y] + 2)
            elif da > 0 and len(preds) < 2:
                clauses.append(f"{a} ranks strictly higher than {b}.")
                preds.append(lambda assign, x=a, y=b: assign[x] > assign[y])
            # Check how many permutations satisfy current clauses
            sols = [
                perm
                for perm in itertools.permutations(range(1, k + 1))
                if all(p(dict(zip(people, perm, strict=True))) for p in preds)
            ]
            if len(sols) == 1:
                break
        sols = [
            perm
            for perm in itertools.permutations(range(1, k + 1))
            if all(p(dict(zip(people, perm, strict=True))) for p in preds)
        ]
        if len(sols) != 1:
            continue
        query_person = people[rng.randrange(k)]
        gold_rank = str(rank_of[query_person])
        role_hint = roles_pool[idx % len(roles_pool)]
        prompt = (
            f"Four candidates ({', '.join(people)}) received distinct integer scores from 1 (lowest) to 4 (highest) "
            f"on a {role_hint} fellowship exam. Every statement below holds:\n"
            + "\n".join(f"- {c}" for c in clauses)
            + f"\nDetermine the unique rank of {query_person}. Put only the single integer inside \\boxed{{}}."
        )
        rows.append(
            {
                "id": f"formal_logic_{seed}_{len(rows)}",
                "domain": "nonstem_formal_logic",
                "split_group": f"logic_role:{role_hint}",
                "effort": "low",
                "verifier": "math_symbolic",
                "problem": prompt,
                "answer": gold_rank,
                "source": "synthetic_csp_logic_v8",
                "published_date": "2026-12-09",
            }
        )
    return rows


# --------------------------------------------------------------------------- Stream 4: Post-Cutoff DeepSearch Grounding


_PROMPT_ECHO_MARKERS = (
    "answer strictly from the 2026 documents below",
    "published 2026-",
    "if unsupported, state 'insufficient evidence'",
)


def verify_deepsearch_with_diagnostic(
    content: str, spec_json: str, *, prompt_text: str | None = None
) -> tuple[float, str]:
    """Deterministic verifier for multi-doc DeepSearch citation grounding & calibrated unanswerable abstention."""
    if not content or not content.strip():
        return 0.0, "DeepSearchError: empty response."
    if _BOXED_OR_ATEM_LEAK_RE.search(content):
        return 0.0, "LeakError: forbidden \\boxed{} or <atem: tag in DeepSearch synthesis."
    low = content.lower()
    if any(marker in low for marker in _PROMPT_ECHO_MARKERS):
        return 0.0, "EchoError: response echoed raw prompt/document headers instead of synthesizing an answer."
    if prompt_text:
        p_norm = re.sub(r"\s+", " ", prompt_text.strip().lower())
        c_norm = re.sub(r"\s+", " ", low)
        if len(c_norm) >= 120 and c_norm in p_norm:
            return 0.0, "EchoError: response copied raw prompt text verbatim."
    spec = json.loads(spec_json)
    cited = {f"doc_{m}" for m in _CITATION_RE.findall(content)}
    valid_docs = set(spec.get("valid_docs", spec.get("required_docs", [])))
    bogus_docs = sorted(cited - valid_docs)
    if bogus_docs:
        return 0.0, f"HallucinatedCitation: cited nonexistent source(s) {bogus_docs[:2]}."
    if spec.get("unanswerable"):
        if _ABSTAIN_RE.search(content):
            return 1.0, "OK"
        return 0.0, "CalibrationError: documents lack the requested fact; state 'Insufficient evidence'."
    req_docs = set(spec.get("required_docs", []))
    # Reject shotgun citation stuffing (citing all 4-6 documents to game required_docs).
    if len(valid_docs) >= 4 and len(req_docs) <= 2 and len(cited) >= len(valid_docs):
        return 0.0, "ShotgunCitationError: cited every document indiscriminately instead of supporting sources."
    missing_facts = [f for f in spec.get("required_facts", []) if str(f).lower() not in low]
    if missing_facts:
        return 0.0, f"FactError: missing grounded fact(s) {missing_facts[:2]}."
    missing_docs = sorted(req_docs - cited)
    if missing_docs:
        return 0.0, f"CitationError: missing required citation(s) {missing_docs[:2]}."
    return 1.0, "OK"


_QUANT_FACT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:%|MW|GW|kW|GB|GiB|TB|ms|us|ns|MHz|GHz|km|kg|eV|MeV|GeV|K|tokens|tok/s|TFLOP/s)\b",
    flags=re.IGNORECASE,
)


def _extract_doc_snippet_from_markdown(
    *, url: str, title: str, markdown: str, published_date: str | None
) -> dict[str, str] | None:
    """Turn a scraped Firecrawl 2026+ page into a grounded DeepSearch document card with an exact extractive fact."""
    cleaned = re.sub(r"\s+", " ", markdown or "").strip()
    if len(cleaned) < 200 or not is_text_self_contained(cleaned[:2000]):
        return None
    excerpt = cleaned[:2800]
    m = _QUANT_FACT_RE.search(excerpt)
    if not m:
        return None
    host = re.sub(r"^https?://", "", url).split("/")[0].lower() or "web"
    cluster_hash = hashlib.sha256(host.encode("utf-8")).hexdigest()[:10]
    return {
        "cluster": f"web_ds_{cluster_hash}",
        "title": (title or host)[:140],
        "fact_key": "quantitative_figure",
        "fact_val": m.group(0).strip(),
        "body": excerpt,
        "published_date": published_date or "2026-06-15",
        "source_url": url,
    }


def generate_deepsearch_grounding_tasks(
    doc_snippets: list[dict[str, str]],
    n_items: int,
    *,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Build multi-document synthesis & calibrated abstention tasks partitioned into disjoint document clusters so
    zero document paragraphs ever cross between Train and Dev-Val."""
    rng = random.Random(seed)
    n_clusters = 8
    synth_docs = [
        {
            "cluster": f"ds_cluster_{k // 4}",
            "title": f"Sector-{k // 4} Report #{k}",
            "fact_key": f"metric_{k}",
            "fact_val": f"{100 + 17 * k}.{k % 9} MW",
            "body": (
                f"In Q{1 + (k % 4)} 2026, station {chr(65 + (k % 26))}-{k} logged {100 + 17 * k}.{k % 9} MW "
                f"studying {_DEFAULT_TOPICS[k % len(_DEFAULT_TOPICS)]} at site code {300 + 13 * k}."
            ),
            "published_date": "2026-06-15",
        }
        for k in range(n_clusters * 4)
    ]
    base_docs = list(doc_snippets) if len(doc_snippets) >= 8 else (list(doc_snippets) + synth_docs)
    by_cluster: dict[str, list[dict[str, str]]] = {}
    for idx_d, doc in enumerate(base_docs):
        cl = str(doc.get("cluster") or f"ds_cluster_{idx_d // 4}")
        by_cluster.setdefault(cl, []).append(doc)
    # Group singleton web clusters into disjoint 6-doc packs (~3.5K-5K tokens exercising Muse's 13 NoPE layers past
    # the 2,048t SWA window!) while keeping source hosts strictly isolated per pack.
    pack_size = 6 if len(doc_snippets) >= 12 else 4
    singletons = [docs[0] for _c, docs in sorted(by_cluster.items()) if len(docs) == 1]
    for p_idx in range(0, len(singletons) - 1, pack_size):
        chunk = singletons[p_idx : p_idx + pack_size]
        if len(chunk) >= 2:
            by_cluster[f"web_pack_{p_idx // pack_size}"] = chunk
    clusters = sorted(c for c, docs in by_cluster.items() if len(docs) >= 2)
    rows: list[dict[str, Any]] = []
    for i in range(n_items):
        cl = clusters[i % len(clusters)]
        cl_docs = by_cluster[cl]
        pack = rng.sample(cl_docs, min(pack_size, len(cl_docs)))
        unanswerable = (i % 4) == 0
        rendered_docs = "\n\n".join(
            f"[doc_{j + 1}] {d['title']} (published {d.get('published_date', '2026-06-15')}):\n{d['body']}"
            for j, d in enumerate(pack)
        )
        if unanswerable:
            prompt = (
                f"Answer strictly from the 2026 documents below (`[doc_k]` citations). "
                f"If unsupported, state 'Insufficient evidence'.\n\n{rendered_docs}\n\n"
                f"Question: What 2027 audit deficit was reported for unlisted Site Omega-{900 + i}?"
            )
            spec = {"unanswerable": True, "valid_docs": [f"doc_{j + 1}" for j in range(len(pack))]}
        else:
            if len(pack) >= 6:
                # 2-doc cross-source synthesis across 6-doc (~4K token) NoPE packs (prevents trivial 1-doc lookup!)
                idx_a, idx_b = sorted(rng.sample(range(len(pack)), 2))
                doc_a, doc_b = pack[idx_a], pack[idx_b]
                prompt = (
                    "Synthesize strictly from the 2026 documents below, citing BOTH supporting `[doc_k]` tags and "
                    "stating the exact quantitative figures from each source.\n\n"
                    f"{rendered_docs}\n\n"
                    f"Question: Compare the quantitative metrics reported in '{doc_a['title']}' and "
                    f"'{doc_b['title']}', citing each source and quoting both exact figures."
                )
                spec = {
                    "unanswerable": False,
                    "required_facts": [doc_a["fact_val"], doc_b["fact_val"]],
                    "required_docs": [f"doc_{idx_a + 1}", f"doc_{idx_b + 1}"],
                    "valid_docs": [f"doc_{j + 1}" for j in range(len(pack))],
                }
            else:
                t_idx = rng.randrange(len(pack))
                target = pack[t_idx]
                prompt = (
                    "Answer strictly from the 2026 documents below, citing the supporting `[doc_k]` tag and exact metric.\n\n"
                    f"{rendered_docs}\n\n"
                    f"Question: What exact quantitative figure is reported in '{target['title']}'?"
                )
                spec = {
                    "unanswerable": False,
                    "required_facts": [target["fact_val"]],
                    "required_docs": [f"doc_{t_idx + 1}"],
                    "valid_docs": [f"doc_{j + 1}" for j in range(len(pack))],
                }
        rows.append(
            {
                "id": f"deepsearch_2026_{seed}_{i}",
                "domain": "deepsearch_grounded",
                "split_group": cl,
                "effort": "medium",
                "verifier": "deepsearch_grounded",
                "problem": prompt,
                "answer": json.dumps(spec, sort_keys=True),
                "source": "deepsearch_web_v8" if cl.startswith("web_") else "deepsearch_synthesis_v8",
                "published_date": pack[0].get("published_date", "2026-06-15"),
            }
        )
    return rows


# --------------------------------------------------------------------------- Stream 6: Full 25-Family Official IFEval


def generate_full_ifeval_25_tasks(
    n_items: int,
    *,
    topics: list[str] | None = None,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Generate multi-constraint IF prompts spanning ALL 25/25 official Google IFEval families with zero monotony."""
    rng = random.Random(seed)
    topic_pool = list(topics) if topics else list(_DEFAULT_TOPICS)
    closers = ("Verification complete.", "End of engineering brief.", "All checks confirmed.")
    keywords_pool = ("resilience", "calibration", "stability", "efficiency", "throughput", "latency")
    forb_pool = ("very", "simply", "actually", "basically", "obviously")
    lang_specs = (
        ("es", "Spanish"),
        ("fr", "French"),
        ("de", "German"),
        ("it", "Italian"),
        ("ja", "Japanese"),
        ("zh", "Chinese"),
    )
    rows: list[dict[str, Any]] = []
    for i in range(n_items):
        topic = topic_pool[i % len(topic_pool)]
        variant = i % 12
        if variant == 0:
            kw = keywords_pool[i % len(keywords_pool)]
            ids = ["punctuation:no_comma", "keywords:existence", "length_constraints:number_words"]
            kws = [{}, {"keywords": [kw]}, {"num_words": 35, "relation": "at least"}]
            prompt = (
                f"Write a concise technical overview of {topic}. Follow ALL constraints strictly: "
                f"(1) Do not use any commas anywhere; (2) Include the word '{kw}'; "
                f"(3) Write at least 35 words."
            )
        elif variant == 1:
            n_bul = rng.choice([3, 4])
            forb = forb_pool[i % len(forb_pool)]
            ids = ["detectable_format:number_bullet_lists", "keywords:forbidden_words"]
            kws = [{"num_bullets": n_bul}, {"forbidden_words": [forb]}]
            prompt = (
                f"Summarize key tradeoffs in {topic} using EXACTLY {n_bul} markdown bullets (starting with '- ' or '* '). "
                f"Do not use the forbidden word '{forb}'."
            )
        elif variant == 2:
            closer = closers[i % len(closers)]
            ids = ["detectable_format:title", "startend:end_checker", "length_constraints:number_sentences"]
            kws = [{}, {"end_phrase": closer}, {"num_sentences": 3, "relation": "at least"}]
            prompt = (
                f"Write a short analysis of {topic}. Include a title wrapped in <<double angle brackets>>, "
                f"write at least 3 sentences, and end your response with the exact phrase: {closer}"
            )
        elif variant == 3:
            ids = ["detectable_format:json_format", "keywords:existence"]
            kws = [{}, {"keywords": ["risk", "mitigation"]}]
            prompt = (
                f"Output ONLY a valid JSON object describing {topic}. "
                f"Your JSON must contain the words 'risk' and 'mitigation'."
            )
        elif variant == 4:
            ids = ["length_constraints:number_paragraphs", "detectable_content:postscript"]
            kws = [{"num_paragraphs": 2}, {"postscript_marker": "P.S."}]
            prompt = (
                f"Explain {topic} in EXACTLY 2 paragraphs separated by '***' on its own line. "
                f"Include a postscript starting with 'P.S.' at the end."
            )
        elif variant == 5:
            ids = ["detectable_format:multiple_sections", "detectable_format:number_highlighted_sections"]
            kws = [{"section_spliter": "SECTION", "num_sections": 2}, {"num_highlights": 2}]
            prompt = (
                f"Outline {topic} with at least 2 sections labeled 'SECTION 1' and 'SECTION 2', "
                f"and highlight at least 2 key terms using *single asterisks*."
            )
        elif variant == 6:
            ids = ["startend:quotation", "change_case:english_lowercase", "punctuation:no_comma"]
            kws = [{}, {}, {}]
            prompt = (
                f"Write a single brief summary of {topic} wrapped completely in double quotation marks, "
                f"using strictly lowercase English letters and zero commas."
            )
        elif variant == 7:
            kw = keywords_pool[i % len(keywords_pool)]
            ids = ["keywords:frequency", "keywords:letter_frequency", "detectable_content:number_placeholders"]
            kws = [
                {"keyword": kw, "frequency": 2, "relation": "at least"},
                {"letter": "e", "let_frequency": 5, "let_relation": "at least"},
                {"num_placeholders": 2},
            ]
            prompt = (
                f"Draft an engineering checklist for {topic}. Use the word '{kw}' at least 2 times, "
                f"include at least 5 occurrences of the letter 'e', and insert at least 2 bracketed placeholders "
                f"like [operator_name] and [date]."
            )
        elif variant == 8:
            ids = ["change_case:english_capital", "change_case:capital_word_frequency"]
            kws = [{}, {"capital_frequency": 8, "capital_relation": "at least"}]
            prompt = (
                f"Write an urgent alert notice about {topic} using ONLY ALL-CAPITAL ENGLISH LETTERS "
                f"with at least 8 all-capital words."
            )
        elif variant == 9:
            lead = keywords_pool[i % len(keywords_pool)].capitalize()
            ids = ["length_constraints:nth_paragraph_first_word", "combination:repeat_prompt"]
            req_prefix = f"Reviewing {topic}:"
            kws = [
                {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": lead},
                {"prompt_to_repeat": req_prefix},
            ]
            prompt = (
                f"First repeat the exact prefix '{req_prefix}' verbatim at the start of your reply. "
                f"Write EXACTLY 2 paragraphs separated by a blank line about {topic}, "
                f"and start paragraph 2 with the exact word '{lead}'."
            )
        elif variant == 10:
            ids = ["combination:two_responses", "detectable_format:constrained_response"]
            kws = [{}, {}]
            prompt = (
                f"Assess whether {topic} is viable at utility scale. Provide TWO distinct responses separated by "
                f"'******', and include one of the exact phrases 'My answer is yes.', 'My answer is no.', or "
                f"'My answer is maybe.'."
            )
        else:
            lang_code, lang_name = lang_specs[i % len(lang_specs)]
            ids = ["language:response_language", "length_constraints:number_sentences"]
            kws = [{"language": lang_code}, {"num_sentences": 2, "relation": "at least"}]
            prompt = (
                f"Respond strictly in {lang_name} ({lang_code}) with at least 2 sentences explaining {topic}. "
                f"Do not switch to any other language."
            )

        unknown = [iid for iid in ids if iid not in SUPPORTED_IFEVAL_IDS]
        if unknown:
            raise AssertionError(f"Generated unsupported IFEval instruction IDs: {unknown}")
        rows.append(
            {
                "id": f"ifeval25_{seed}_{i}",
                "domain": "ifeval_multi_25",
                "split_group": f"ifeval_topic:{i % len(topic_pool)}",
                "effort": "low",
                "verifier": "ifeval_official",
                "problem": prompt,
                "answer": json.dumps({"instruction_id_list": ids, "kwargs": kws}, sort_keys=True),
                "source": "synthetic_ifeval25_v8",
                "published_date": "2026-12-09",
            }
        )
    return rows


# Backward-compatible alias for earlier scripts and tests.
generate_full_ifeval_21_tasks = generate_full_ifeval_25_tasks


def generate_ifeval_longform_stress_tasks(
    n_items: int,
    *,
    topics: list[str] | None = None,
    seed: int = 202614,
    domain: str = "ifeval_longform_v14",
    source: str = "synthetic_ifeval_longform_v14",
) -> list[dict[str, Any]]:
    """Generate long-form and bidirectional length-calibrated multi-constraint IFEval tasks covering high-threshold
    'at least' word/sentence/letter/keyword/highlight/paragraph constraints alongside tight upper-bound calibration."""
    rng = random.Random(seed)
    topic_pool = list(topics) if topics else list(_DEFAULT_TOPICS)
    closers = (
        "All technical specifications verified.",
        "End of comprehensive analysis.",
        "Further evaluation remains ongoing.",
        "This concludes the engineering brief.",
    )
    keywords_pool = (
        "resilience",
        "calibration",
        "stability",
        "efficiency",
        "throughput",
        "architecture",
        "reliability",
        "optimization",
        "mechanism",
        "benchmark",
        "integration",
        "diagnostics",
    )
    forb_pool = ("very", "simply", "actually", "basically", "obviously", "trivial", "merely", "just")
    letters_pool = ("r", "s", "t", "n", "l", "c", "m", "p")
    rows: list[dict[str, Any]] = []
    for i in range(n_items):
        topic = topic_pool[i % len(topic_pool)]
        variant = i % 12
        if variant == 0:
            min_w = rng.choice([300, 350, 400, 450, 500, 550])
            forb = [forb_pool[i % len(forb_pool)], forb_pool[(i + 3) % len(forb_pool)]]
            ids = ["length_constraints:number_words", "detectable_format:title", "keywords:forbidden_words"]
            kws = [{"num_words": min_w, "relation": "at least"}, {}, {"forbidden_words": forb}]
            prompt = (
                f"Write a detailed, thorough technical essay on {topic}. "
                f"Include a title wrapped in <<double angle brackets>>, write at least {min_w} words, "
                f"and never use the forbidden words '{forb[0]}' or '{forb[1]}'."
            )
        elif variant == 1:
            min_s = rng.choice([16, 18, 20, 24, 28])
            min_h = rng.choice([4, 5, 6, 7])
            ids = ["length_constraints:number_sentences", "detectable_format:number_highlighted_sections"]
            kws = [{"num_sentences": min_s, "relation": "at least"}, {"num_highlights": min_h}]
            prompt = (
                f"Provide an in-depth explanation of {topic}. Your response must contain at least {min_s} complete "
                f"sentences and highlight at least {min_h} distinct technical concepts using *single asterisks* "
                f"or **double asterisks**."
            )
        elif variant == 2:
            min_w = rng.choice([280, 320, 380, 440])
            ch = letters_pool[i % len(letters_pool)]
            min_ch = rng.choice([22, 28, 34, 40])
            ids = ["length_constraints:number_words", "keywords:letter_frequency", "punctuation:no_comma"]
            kws = [
                {"num_words": min_w, "relation": "at least"},
                {"letter": ch, "let_frequency": min_ch, "let_relation": "at least"},
                {},
            ]
            prompt = (
                f"Write an extended analysis of {topic} using clear declarative prose. "
                f"Follow every rule strictly: write at least {min_w} words, include the letter '{ch}' "
                f"at least {min_ch} times, and do not use any commas anywhere in your reply."
            )
        elif variant == 3:
            kw = keywords_pool[i % len(keywords_pool)]
            freq = rng.choice([4, 5, 6, 7])
            min_w = rng.choice([280, 340, 420, 480])
            ids = ["keywords:frequency", "length_constraints:number_words", "detectable_content:postscript"]
            kws = [
                {"keyword": kw, "frequency": freq, "relation": "at least"},
                {"num_words": min_w, "relation": "at least"},
                {"postscript_marker": "P.S."},
            ]
            prompt = (
                f"Write a comprehensive design report on {topic}. Write at least {min_w} words, "
                f"use the exact word '{kw}' at least {freq} times, and finish with a postscript starting with 'P.S.'."
            )
        elif variant == 4:
            n_sec = rng.choice([3, 4, 5])
            min_s = rng.choice([15, 18, 22, 25])
            min_h = rng.choice([5, 6, 7, 8])
            ids = [
                "detectable_format:multiple_sections",
                "length_constraints:number_sentences",
                "detectable_format:number_highlighted_sections",
            ]
            kws = [
                {"section_spliter": "SECTION", "num_sections": n_sec},
                {"num_sentences": min_s, "relation": "at least"},
                {"num_highlights": min_h},
            ]
            prompt = (
                f"Produce a multi-part technical guide to {topic}. Organize it into at least {n_sec} sections "
                f"labeled 'SECTION 1' through 'SECTION {n_sec}', include at least {min_s} sentences overall, "
                f"and highlight at least {min_h} key terms with *asterisks*."
            )
        elif variant == 5:
            n_par = rng.choice([3, 4, 5])
            min_w = rng.choice([300, 360, 420, 500])
            closer = closers[i % len(closers)]
            ids = [
                "length_constraints:number_paragraphs",
                "length_constraints:number_words",
                "startend:end_checker",
            ]
            kws = [
                {"num_paragraphs": n_par},
                {"num_words": min_w, "relation": "at least"},
                {"end_phrase": closer},
            ]
            prompt = (
                f"Discuss {topic} in EXACTLY {n_par} well-developed paragraphs separated by '***' on its own line. "
                f"Write at least {min_w} words total, and end your response with the exact sentence: {closer}"
            )
        elif variant == 6:
            n_bul = rng.choice([5, 6, 7, 8])
            min_w = rng.choice([260, 320, 380])
            kw1 = keywords_pool[i % len(keywords_pool)]
            kw2 = keywords_pool[(i + 5) % len(keywords_pool)]
            ids = [
                "detectable_format:number_bullet_lists",
                "length_constraints:number_words",
                "keywords:existence",
            ]
            kws = [
                {"num_bullets": n_bul},
                {"num_words": min_w, "relation": "at least"},
                {"keywords": [kw1, kw2]},
            ]
            prompt = (
                f"Provide a thorough breakdown of {topic} using EXACTLY {n_bul} detailed markdown bullet points "
                f"(each line starting with '- ' or '* '). Write at least {min_w} words total and include both "
                f"'{kw1}' and '{kw2}'."
            )
        elif variant == 7:
            ch = letters_pool[(i + 2) % len(letters_pool)]
            min_ch = rng.choice([25, 32, 40])
            n_ph = rng.choice([4, 5, 6])
            min_s = rng.choice([14, 18, 22])
            ids = [
                "keywords:letter_frequency",
                "detectable_content:number_placeholders",
                "length_constraints:number_sentences",
            ]
            kws = [
                {"letter": ch, "let_frequency": min_ch, "let_relation": "at least"},
                {"num_placeholders": n_ph},
                {"num_sentences": min_s, "relation": "at least"},
            ]
            prompt = (
                f"Draft an operational runbook template for {topic}. Write at least {min_s} sentences, "
                f"include at least {n_ph} bracketed placeholders such as [owner] and [threshold], "
                f"and ensure the letter '{ch}' appears at least {min_ch} times."
            )
        elif variant == 8:
            min_cap = rng.choice([12, 16, 20, 24])
            min_w = rng.choice([240, 300, 360])
            ids = [
                "change_case:capital_word_frequency",
                "length_constraints:number_words",
                "detectable_format:title",
            ]
            kws = [
                {"capital_frequency": min_cap, "capital_relation": "at least"},
                {"num_words": min_w, "relation": "at least"},
                {},
            ]
            prompt = (
                f"Write a technical advisory bulletin about {topic}. Include a title inside <<double angle brackets>>, "
                f"write at least {min_w} words, and use at least {min_cap} ALL-CAPITAL emphasis words."
            )
        elif variant == 9:
            n_par = rng.choice([3, 4])
            nth = rng.choice([2, n_par])
            lead = keywords_pool[i % len(keywords_pool)].capitalize()
            min_w = rng.choice([260, 330, 400])
            ids = ["length_constraints:nth_paragraph_first_word", "length_constraints:number_words"]
            kws = [
                {"num_paragraphs": n_par, "nth_paragraph": nth, "first_word": lead},
                {"num_words": min_w, "relation": "at least"},
            ]
            prompt = (
                f"Write EXACTLY {n_par} paragraphs separated by blank lines analyzing {topic}. "
                f"Paragraph {nth} must start with the exact word '{lead}', and the entire response must contain "
                f"at least {min_w} words."
            )
        elif variant == 10:
            min_w = rng.choice([300, 360, 420])
            kw = keywords_pool[(i + 1) % len(keywords_pool)]
            freq = rng.choice([3, 4, 5])
            ids = ["combination:two_responses", "length_constraints:number_words", "keywords:frequency"]
            kws = [
                {},
                {"num_words": min_w, "relation": "at least"},
                {"keyword": kw, "frequency": freq, "relation": "at least"},
            ]
            prompt = (
                f"Present TWO distinct engineering perspectives on {topic}, separated by '******' on its own line. "
                f"Across both responses combined, write at least {min_w} words and use the word '{kw}' "
                f"at least {freq} times."
            )
        else:
            max_w = rng.choice([85, 100, 120, 140])
            min_s = rng.choice([5, 6, 7])
            forb = [forb_pool[i % len(forb_pool)]]
            ids = [
                "length_constraints:number_words",
                "length_constraints:number_sentences",
                "keywords:forbidden_words",
            ]
            kws = [
                {"num_words": max_w, "relation": "less than"},
                {"num_sentences": min_s, "relation": "at least"},
                {"forbidden_words": forb},
            ]
            prompt = (
                f"Summarize {topic} in strictly fewer than {max_w} words while using at least {min_s} distinct "
                f"sentences. Do not use the word '{forb[0]}'."
            )

        unknown = [iid for iid in ids if iid not in SUPPORTED_IFEVAL_IDS]
        if unknown:
            raise AssertionError(f"Generated unsupported IFEval instruction IDs: {unknown}")
        rows.append(
            {
                "id": f"ifeval_lf_{seed}_{i}",
                "domain": domain,
                "split_group": f"ifeval_lf_topic:{i % len(topic_pool)}",
                "effort": "medium",
                "verifier": "ifeval_official",
                "problem": prompt,
                "answer": json.dumps({"instruction_id_list": ids, "kwargs": kws}, sort_keys=True),
                "source": source,
                "published_date": "2026-12-10",
            }
        )
    return rows


def generate_ifeval_diverse_longform_train_tasks(
    n_items: int,
    *,
    topics: list[str] | None = None,
    seed: int = 2026149,
) -> list[dict[str, Any]]:
    """Generate diverse, naturally phrased long-form & bidirectional instruction-following training tasks with
    varied personas/genres so zero 5-gram boilerplate overlaps with eval stress sets or google/IFEval."""
    rng = random.Random(seed)
    topic_pool = list(topics) if topics else list(_DEFAULT_TOPICS)
    genres = (
        "monograph chapter",
        "field practitioner memo",
        "graduate seminar lecture note",
        "peer-review commentary",
        "operations whitepaper",
        "historical case chronicle",
        "policy briefing dossier",
        "research lab handbook entry",
        "system architecture postmortem",
        "onboarding tutorial article",
    )
    audiences = (
        "new doctoral fellows",
        "municipal infrastructure planners",
        "reliability engineers",
        "interdisciplinary committee reviewers",
        "senior systems architects",
        "regulatory auditors",
    )
    closers = (
        "Review logged for archival signoff.",
        "Assessment ready for committee circulation.",
        "Field dossier closed.",
        "Findings recorded for quarterly audit.",
    )
    keywords_pool = (
        "framework",
        "bottleneck",
        "governance",
        "scalability",
        "telemetry",
        "durability",
        "precision",
        "methodology",
        "workflow",
        "verification",
        "mitigation",
        "adaptation",
    )
    forb_pool = ("really", "totally", "literally", "clearly", "certainly", "easy", "simple", "huge")
    letters_pool = ("a", "d", "e", "h", "i", "o", "u", "g")
    rows: list[dict[str, Any]] = []
    for i in range(n_items):
        topic = topic_pool[i % len(topic_pool)]
        genre = genres[(i + rng.randint(0, 3)) % len(genres)]
        aud = audiences[(i + rng.randint(0, 2)) % len(audiences)]
        variant = i % 12
        if variant == 0:
            min_w = rng.choice([280, 340, 410, 470, 530])
            forb = [forb_pool[i % len(forb_pool)], forb_pool[(i + 2) % len(forb_pool)]]
            ids = ["length_constraints:number_words", "detectable_format:title", "keywords:forbidden_words"]
            kws = [{"num_words": min_w, "relation": "at least"}, {}, {"forbidden_words": forb}]
            prompt = (
                f"Prepare a {genre} aimed at {aud} examining {topic}. "
                f"Open with a heading enclosed inside <<...>>, expand your discussion to {min_w} or more words, "
                f"and completely omit '{forb[0]}' and '{forb[1]}'."
            )
        elif variant == 1:
            min_s = rng.choice([15, 19, 23, 27])
            min_h = rng.choice([4, 5, 6, 7])
            ids = ["length_constraints:number_sentences", "detectable_format:number_highlighted_sections"]
            kws = [{"num_sentences": min_s, "relation": "at least"}, {"num_highlights": min_h}]
            prompt = (
                f"Compose a {genre} for {aud} unpacking {topic}. "
                f"Make sure your writeup reaches {min_s} sentences minimum while emphasizing {min_h} or more "
                f"important phrases wrapped in *italics* or **bold**."
            )
        elif variant == 2:
            min_w = rng.choice([270, 330, 390, 450])
            ch = letters_pool[i % len(letters_pool)]
            min_ch = rng.choice([24, 30, 38, 45])
            ids = ["length_constraints:number_words", "keywords:letter_frequency", "punctuation:no_comma"]
            kws = [
                {"num_words": min_w, "relation": "at least"},
                {"letter": ch, "let_frequency": min_ch, "let_relation": "at least"},
                {},
            ]
            prompt = (
                f"Author a {genre} for {aud} covering {topic} without placing even one comma anywhere. "
                f"Ensure the total word count hits {min_w} words minimum and the character '{ch}' occurs "
                f"{min_ch} or more times."
            )
        elif variant == 3:
            kw = keywords_pool[i % len(keywords_pool)]
            freq = rng.choice([4, 5, 6, 7])
            min_w = rng.choice([290, 350, 430, 490])
            ids = ["keywords:frequency", "length_constraints:number_words", "detectable_content:postscript"]
            kws = [
                {"keyword": kw, "frequency": freq, "relation": "at least"},
                {"num_words": min_w, "relation": "at least"},
                {"postscript_marker": "P.S."},
            ]
            prompt = (
                f"As a {genre} addressed to {aud}, evaluate {topic} in depth ({min_w}+ words). "
                f"Weave the term '{kw}' in {freq} or more times, and append a closing P.S. remark at the bottom."
            )
        elif variant == 4:
            n_sec = rng.choice([3, 4, 5])
            min_s = rng.choice([16, 20, 24])
            min_h = rng.choice([5, 6, 8])
            ids = [
                "detectable_format:multiple_sections",
                "length_constraints:number_sentences",
                "detectable_format:number_highlighted_sections",
            ]
            kws = [
                {"section_spliter": "SECTION", "num_sections": n_sec},
                {"num_sentences": min_s, "relation": "at least"},
                {"num_highlights": min_h},
            ]
            prompt = (
                f"Structure a {genre} for {aud} investigating {topic} using headers SECTION 1 up to SECTION {n_sec}. "
                f"Deliver {min_s} sentences minimum across the text and call out {min_h}+ key expressions in *stars*."
            )
        elif variant == 5:
            n_par = rng.choice([3, 4, 5])
            min_w = rng.choice([310, 370, 440, 510])
            closer = closers[i % len(closers)]
            ids = [
                "length_constraints:number_paragraphs",
                "length_constraints:number_words",
                "startend:end_checker",
            ]
            kws = [
                {"num_paragraphs": n_par},
                {"num_words": min_w, "relation": "at least"},
                {"end_phrase": closer},
            ]
            prompt = (
                f"Draft a {genre} for {aud} on {topic} divided into precisely {n_par} blocks delimited by '***'. "
                f"Expand to {min_w} words or more, terminating verbatim with: {closer}"
            )
        elif variant == 6:
            n_bul = rng.choice([5, 6, 7, 8])
            min_w = rng.choice([250, 310, 370])
            kw1 = keywords_pool[i % len(keywords_pool)]
            kw2 = keywords_pool[(i + 4) % len(keywords_pool)]
            ids = [
                "detectable_format:number_bullet_lists",
                "length_constraints:number_words",
                "keywords:existence",
            ]
            kws = [
                {"num_bullets": n_bul},
                {"num_words": min_w, "relation": "at least"},
                {"keywords": [kw1, kw2]},
            ]
            prompt = (
                f"Compile a {genre} for {aud} regarding {topic} formatted strictly as {n_bul} itemized '- ' bullets. "
                f"Your list must span {min_w} or more words altogether and mention both '{kw1}' and '{kw2}'."
            )
        elif variant == 7:
            ch = letters_pool[(i + 3) % len(letters_pool)]
            min_ch = rng.choice([25, 34, 42])
            n_ph = rng.choice([4, 5, 6])
            min_s = rng.choice([14, 18, 22])
            ids = [
                "keywords:letter_frequency",
                "detectable_content:number_placeholders",
                "length_constraints:number_sentences",
            ]
            kws = [
                {"letter": ch, "let_frequency": min_ch, "let_relation": "at least"},
                {"num_placeholders": n_ph},
                {"num_sentences": min_s, "relation": "at least"},
            ]
            prompt = (
                f"Create a fill-in {genre} for {aud} addressing {topic}. "
                f"Embed {n_ph} or more square-bracketed slots like [lead_name] or [site_id], "
                f"provide {min_s}+ complete sentences, and use the letter '{ch}' no fewer than {min_ch} times."
            )
        elif variant == 8:
            min_cap = rng.choice([12, 16, 20, 24])
            min_w = rng.choice([240, 300, 370])
            ids = [
                "change_case:capital_word_frequency",
                "length_constraints:number_words",
                "detectable_format:title",
            ]
            kws = [
                {"capital_frequency": min_cap, "capital_relation": "at least"},
                {"num_words": min_w, "relation": "at least"},
                {},
            ]
            prompt = (
                f"Issue a {genre} to {aud} evaluating {topic}. Start with a <<headline>>, "
                f"reach {min_w}+ words total, and capitalize {min_cap} or more full words in ALL CAPS for emphasis."
            )
        elif variant == 9:
            n_par = rng.choice([3, 4])
            nth = rng.choice([2, n_par])
            lead = keywords_pool[i % len(keywords_pool)].capitalize()
            min_w = rng.choice([260, 330, 410])
            ids = ["length_constraints:nth_paragraph_first_word", "length_constraints:number_words"]
            kws = [
                {"num_paragraphs": n_par, "nth_paragraph": nth, "first_word": lead},
                {"num_words": min_w, "relation": "at least"},
            ]
            prompt = (
                f"Compose a {genre} for {aud} exploring {topic} across exactly {n_par} blank-line-separated paragraphs "
                f"totaling {min_w}+ words, beginning paragraph #{nth} with the word '{lead}'."
            )
        elif variant == 10:
            min_w = rng.choice([300, 360, 430])
            kw = keywords_pool[(i + 2) % len(keywords_pool)]
            freq = rng.choice([3, 4, 5])
            ids = ["combination:two_responses", "length_constraints:number_words", "keywords:frequency"]
            kws = [
                {},
                {"num_words": min_w, "relation": "at least"},
                {"keyword": kw, "frequency": freq, "relation": "at least"},
            ]
            prompt = (
                f"Contrast two competing viewpoints in a {genre} for {aud} about {topic}, split by '******'. "
                f"Together both halves must surpass {min_w} words and feature '{kw}' {freq} or more times."
            )
        else:
            max_w = rng.choice([80, 95, 115, 135])
            min_s = rng.choice([5, 6, 7])
            forb = [forb_pool[i % len(forb_pool)]]
            ids = [
                "length_constraints:number_words",
                "length_constraints:number_sentences",
                "keywords:forbidden_words",
            ]
            kws = [
                {"num_words": max_w, "relation": "less than"},
                {"num_sentences": min_s, "relation": "at least"},
                {"forbidden_words": forb},
            ]
            prompt = (
                f"Deliver a crisp {genre} for {aud} on {topic} staying strictly under {max_w} words "
                f"yet spanning {min_s} or more sentences, completely avoiding '{forb[0]}'."
            )

        unknown = [iid for iid in ids if iid not in SUPPORTED_IFEVAL_IDS]
        if unknown:
            raise AssertionError(f"Generated unsupported IFEval instruction IDs: {unknown}")
        rows.append(
            {
                "id": f"ifeval_div_{seed}_{i}",
                "domain": "v14_ifeval_longform",
                "split_group": f"ifeval_div_topic:{i % len(topic_pool)}",
                "effort": "medium",
                "verifier": "ifeval_official",
                "problem": prompt,
                "answer": json.dumps({"instruction_id_list": ids, "kwargs": kws}, sort_keys=True),
                "source": "v14_stream_a_diverse_longform",
                "published_date": "2026-12-10",
            }
        )
    return rows


def verify_ifeval_with_diagnostic(content: str, spec_json: str) -> tuple[float, str]:
    """Verify official Google IFEval constraints + anti-filler/anti-leak guards, returning violated IDs for Fork-SDPO."""
    if not content or not content.strip():
        return 0.0, "IFError: empty response."
    if _BOXED_OR_ATEM_LEAK_RE.search(content):
        return 0.0, "LeakError: forbidden \\boxed{} or <atem: tag inside instruction-following response."
    spec = json.loads(spec_json)
    # Reject degenerate repetitive filler hacking word/sentence-count constraints in RLVR training!
    words = re.findall(r"[a-zA-Z]+", content.lower())
    if len(words) >= 30 and (len(set(words)) / float(len(words))) < 0.18:
        return 0.0, "FillerError: degenerate low-diversity repetitive filler detected."
    failed = [
        iid
        for iid, kw in zip(spec["instruction_id_list"], spec["kwargs"], strict=True)
        if not verify_ifeval_instruction(content, iid, kw)
    ]
    if failed:
        return 0.0, f"IFError: violated constraint(s) {', '.join(failed)}."
    return 1.0, "OK"


# --------------------------------------------------------------------------- Stream 7: Probe-SD Calibration Metrics


def compute_calibration_metrics(confidences: list[float], correct: list[int], *, n_bins: int = 10) -> dict[str, float]:
    """Compute exact Expected Calibration Error (ECE) and Brier score for Probe-SD calibration auditing."""
    if len(confidences) != len(correct) or not confidences:
        raise ValueError("confidences and correct must be non-empty equal-length sequences.")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    n = len(confidences)
    probs = [float(p) for p in confidences]
    ys = [int(y) for y in correct]
    if any(not math.isfinite(p) or p < 0.0 or p > 1.0 for p in probs):
        raise ValueError("All confidences must be finite probabilities in [0, 1].")
    if any(y not in (0, 1) for y in ys):
        raise ValueError("All correctness labels must be binary 0/1.")
    brier = sum((p - float(y)) ** 2 for p, y in zip(probs, ys, strict=True)) / float(n)
    ece = 0.0
    for b in range(n_bins):
        lo = b / float(n_bins)
        hi = (b + 1) / float(n_bins)
        bucket = [
            (p, y) for p, y in zip(probs, ys, strict=True) if (lo <= p <= hi if b == n_bins - 1 else lo <= p < hi)
        ]
        if not bucket:
            continue
        avg_conf = sum(p for p, _ in bucket) / float(len(bucket))
        avg_acc = sum(y for _, y in bucket) / float(len(bucket))
        ece += (len(bucket) / float(n)) * abs(avg_acc - avg_conf)
    return {"n": float(n), "ece": round(ece, 6), "brier": round(brier, 6), "accuracy": round(sum(ys) / float(n), 6)}


# --------------------------------------------------------------------------- Unified Rich-Feedback Verifier Dispatcher


def verify_v8_completion(item: dict[str, Any], reasoning: str, content: str) -> tuple[float, str]:
    """Unified RLVR + Rich-Feedback Fork-SDPO verifier returning ``(reward, atomic_diagnostic)``."""
    del reasoning
    vtype = str(item.get("verifier") or "")
    if not content or not content.strip():
        return 0.0, "ClosureError: empty to=user answer (unclosed reasoning)."
    if vtype == "atem_tool_dag":
        return verify_atem_tool_call_with_diagnostic(content, str(item["answer"]))
    if vtype == "deepsearch_grounded":
        return verify_deepsearch_with_diagnostic(
            content, str(item["answer"]), prompt_text=str(item.get("problem") or "")
        )
    if vtype == "ifeval_official":
        return verify_ifeval_with_diagnostic(content, str(item["answer"]))
    if vtype == "math_symbolic":
        pred = extract_boxed(content)
        if pred is None:
            return 0.0, "FormatError: missing \\boxed{} final answer in to=user output."
        tol = 0.02 if "physics" in str(item.get("domain", "")) else 1e-6
        if math_equal(pred, str(item["answer"]), rel_tol=tol):
            return 1.0, "OK"
        return 0.0, f"MathError: extracted \\boxed{{{pred[:48]}}} did not match verified answer."
    if vtype == "python_exec":
        code = extract_python_code(content)
        tests = "\n".join(item.get("tests") or [])
        script = f"{code}\n\n{tests}\n"
        if run_python_script(script, timeout_sec=3.0):
            return 1.0, "OK"
        return 0.0, "CodeError: solution failed hidden unit tests or timed out."
    raise ValueError(f"Unknown v8 verifier type: {vtype!r}")


# --------------------------------------------------------------------------- Air-Gapped Train / Dev-Val Splitter


def split_disjoint_train_dev_val(
    rows: list[dict[str, Any]],
    *,
    dev_val_fraction: float = 0.15,
    seed: int = 2026,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Union-Find connected-component, domain-stratified hash split guaranteeing zero ``split_group``, doc-cluster,
    topic, numeric-skeleton, or Python-signature overlap between Train and Dev-Val."""
    if not (0.0 < dev_val_fraction < 0.5):
        raise ValueError(f"dev_val_fraction must lie in (0, 0.5), got {dev_val_fraction}")
    dedup_rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        key = sha256_norm(extract_row_text(row))
        if key in seen:
            continue
        seen.add(key)
        dedup_rows.append(row)
    if not dedup_rows:
        return [], []

    n = len(dedup_rows)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    # Union any rows sharing split_group, numeric skeleton, or code signature into indivisible equivalence classes.
    key_owner: dict[str, int] = {}
    for idx, row in enumerate(dedup_rows):
        txt = extract_row_text(row)
        grp = str(row.get("split_group") or row.get("source_url") or "")
        tokens_to_bind: list[str] = []
        if grp:
            tokens_to_bind.append(f"grp:{grp}")
        num_sk, code_sigs = extract_structural_skeletons(txt)
        if num_sk is not None:
            tokens_to_bind.append(f"num:{num_sk}")
        for sig in code_sigs:
            tokens_to_bind.append(f"sig:{sig}")
        for tok in tokens_to_bind:
            owner = key_owner.get(tok)
            if owner is None:
                key_owner[tok] = idx
            else:
                _union(owner, idx)

    comps_by_root: dict[int, list[dict[str, Any]]] = {}
    for idx, row in enumerate(dedup_rows):
        comps_by_root.setdefault(_find(idx), []).append(row)

    # Group connected components by their majority domain for stratified Train / Dev-Val assignment.
    by_domain_comp: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for root, members in comps_by_root.items():
        dom_counts: dict[str, int] = {}
        for m in members:
            d = str(m.get("domain", "unknown"))
            dom_counts[d] = dom_counts.get(d, 0) + 1
        maj_dom = max(sorted(dom_counts), key=lambda d: dom_counts[d])
        comp_key = str(members[0].get("split_group") or f"comp_{root}")
        by_domain_comp.setdefault(maj_dom, {})[f"{comp_key}#{root}"] = members

    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    for domain in sorted(by_domain_comp):
        comps = by_domain_comp[domain]
        ordered = sorted(comps, key=lambda c: hashlib.sha256(f"{seed}:{domain}:{c}".encode()).hexdigest())
        n_dev = max(1, int(round(len(ordered) * dev_val_fraction))) if len(ordered) >= 2 else 0
        dev_set = set(ordered[:n_dev])
        for c_key in ordered:
            if c_key in dev_set:
                dev_rows.extend(comps[c_key])
            else:
                train_rows.extend(comps[c_key])
    return train_rows, dev_rows


def verify_split_isolation(train_rows: list[dict[str, Any]], dev_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Certify strict Train vs Dev-Val isolation: zero shared exact hashes, zero shared skeletons, zero shared groups."""
    train_hashes = {sha256_norm(extract_row_text(r)) for r in train_rows}
    dev_hashes = {sha256_norm(extract_row_text(r)) for r in dev_rows}
    shared_exact = len(train_hashes & dev_hashes)
    train_groups = {str(r["split_group"]) for r in train_rows if r.get("split_group")}
    dev_groups = {str(r["split_group"]) for r in dev_rows if r.get("split_group")}
    shared_groups = sorted(train_groups & dev_groups)
    aud = ContaminationAuditor([("dev_val", extract_row_text(r)) for r in dev_rows])
    skeleton_leaks = 0
    for r in train_rows:
        if aud.check_text(extract_row_text(r))["skeleton_match"]:
            skeleton_leaks += 1
    return {
        "train_rows": len(train_rows),
        "dev_val_rows": len(dev_rows),
        "shared_exact_hashes": shared_exact,
        "shared_split_groups": shared_groups,
        "skeleton_leaks": skeleton_leaks,
        "isolated": (shared_exact == 0 and not shared_groups and skeleton_leaks == 0),
    }


# --------------------------------------------------------------------------- 6:1 Tavily -> Firecrawl Web Harvester


def harvest_web_streams(
    *,
    tavily_key: str | None,
    firecrawl_key: str | None,
    cache_dir: Path,
    ledger: CreditBudgetLedger,
    max_urls_per_query: int = 6,
    max_workers: int = 4,
    scraped_pages_jsonl: Path | None = None,
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, str]], list[dict[str, Any]]]:
    """Run the concurrent 6:1 Tavily discovery -> pre-filter -> Firecrawl deep extraction funnel with thread-safe
    hard credit caps, returning ``(extracted_items, topic_seeds, deepsearch_docs, raw_pages)``."""
    harvested: list[dict[str, Any]] = []
    topic_seeds: list[str] = []
    deepsearch_docs: list[dict[str, str]] = []
    raw_pages: list[dict[str, Any]] = []
    if not tavily_key:
        return harvested, topic_seeds, deepsearch_docs, raw_pages

    candidate_urls: list[tuple[str, str, str, str | None]] = []
    seen_urls: set[str] = set()
    tavily_cache = cache_dir / "tavily_cache"
    tavily_cache.mkdir(parents=True, exist_ok=True)
    for stream, queries in V8_TAVILY_STREAMS.items():
        for query in queries:
            q_file = tavily_cache / f"{hashlib.sha256(f'{query}|{max_urls_per_query}'.encode()).hexdigest()[:24]}.json"
            if q_file.exists():
                results = json.loads(q_file.read_text(encoding="utf-8"))
            else:
                if not ledger.try_reserve_tavily(2):
                    break
                try:
                    results = tavily_search(query, api_key=tavily_key, max_results=max_urls_per_query)
                except Exception:
                    with ledger._lock:
                        ledger.tavily_used = max(0, ledger.tavily_used - 2)
                    continue
                q_file.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
                ledger.record_tavily(query, len(results), cost=2, already_reserved=True)
            for res in results:
                url = str(res.get("url") or "").strip()
                title = str(res.get("title") or "").strip()
                snippet = str(res.get("content") or "").strip()
                pub_date = str(res.get("published_date") or "").strip() or None
                if stream == "ifeval_topic_seeds" and title:
                    topic_seeds.append(title)
                    continue
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                if not is_text_self_contained(snippet):
                    ledger.record_pre_scrape_rejection()
                    continue
                candidate_urls.append((stream, url, title, pub_date))

    if not firecrawl_key or not candidate_urls:
        return harvested, topic_seeds, deepsearch_docs, raw_pages

    def _scrape_one(entry: tuple[str, str, str, str | None]) -> dict[str, Any] | None:
        stream, url, title, pub_date = entry
        if not ledger.try_reserve_firecrawl(1):
            return None
        try:
            page = firecrawl_scrape(url, api_key=firecrawl_key, cache_dir=cache_dir, delay_sec=0.15)
        except Exception:
            ledger.refund_firecrawl(1, cached=False)
            return None
        ledger.record_firecrawl(url, cached=bool(page.get("_cached")), cost=1, already_reserved=True)
        md = str(page.get("markdown") or "")
        if not md:
            return None
        return {"stream": stream, "url": url, "title": title, "published_date": pub_date, "markdown": md}

    workers = max(1, min(int(max_workers), 8))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_scrape_one, entry) for entry in candidate_urls]
        for fut in as_completed(futs):
            rec = fut.result()
            if rec is None:
                continue
            raw_pages.append(rec)
            stream = rec["stream"]
            url = rec["url"]
            title = rec["title"]
            pub_date = rec["published_date"]
            md = rec["markdown"]
            if stream in ("deepsearch_post_cutoff", "calibration_post_cutoff_2026"):
                ds_doc = _extract_doc_snippet_from_markdown(url=url, title=title, markdown=md, published_date=pub_date)
                if ds_doc is not None:
                    deepsearch_docs.append(ds_doc)
            extracted = (
                extract_fykos_problems(md, domain=stream, source_url=url)
                if "fykos" in url.lower() or "physicsbrawl" in url.lower()
                else extract_verifiable_items(md, domain=stream, source_url=url)
            )
            for item in extracted:
                if is_text_self_contained(item.get("problem", "")):
                    item["published_date"] = pub_date
                    item["post_cutoff_verified"] = is_post_cutoff_date(pub_date)
                    item["split_group"] = f"web_url:{hashlib.sha256(url.encode('utf-8')).hexdigest()[:16]}"
                    harvested.append(item)

    if scraped_pages_jsonl is not None and raw_pages:
        scraped_pages_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with scraped_pages_jsonl.open("w", encoding="utf-8") as f:
            for rec in raw_pages:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return harvested, topic_seeds, deepsearch_docs, raw_pages


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build red-teamed v8 broad RLVR + Fork-SDPO corpus and air-gapped splits.")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--n_atem", type=int, default=120)
    p.add_argument("--n_logic", type=int, default=120)
    p.add_argument("--n_deepsearch", type=int, default=120)
    p.add_argument("--n_ifeval", type=int, default=240)
    p.add_argument("--dev_val_fraction", type=float, default=0.15)
    p.add_argument("--max_tavily_credits", type=int, default=10000)
    p.add_argument("--max_firecrawl_credits", type=int, default=1500)
    p.add_argument("--max_urls_per_query", type=int, default=6)
    p.add_argument("--max_workers", type=int, default=4)
    p.add_argument("--enable_web_harvest", action="store_true")
    p.add_argument("--compile_with_openrouter", action="store_true")
    p.add_argument("--openrouter_max_usd", type=float, default=5.0)
    p.add_argument("--audit_sealed", action="store_true")
    p.add_argument(
        "--sealed_cache", default=None, help="Optional local offline JSONL cache of sealed benchmark splits."
    )
    p.add_argument("--seed", type=int, default=2026)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger = CreditBudgetLedger(
        max_tavily_credits=args.max_tavily_credits,
        max_firecrawl_credits=args.max_firecrawl_credits,
    )
    web_rows: list[dict[str, Any]] = []
    topic_seeds: list[str] = []
    deepsearch_docs: list[dict[str, str]] = []
    raw_pages: list[dict[str, Any]] = []
    if args.enable_web_harvest:
        web_rows, topic_seeds, deepsearch_docs, raw_pages = harvest_web_streams(
            tavily_key=os.environ.get("TAVILY_API_KEY"),
            firecrawl_key=os.environ.get("FIRECRAWL_API_KEY"),
            cache_dir=out_dir / "firecrawl_cache",
            ledger=ledger,
            max_urls_per_query=args.max_urls_per_query,
            max_workers=args.max_workers,
            scraped_pages_jsonl=out_dir / "scraped_pages.jsonl",
        )

    compiled_rows: list[dict[str, Any]] = []
    openrouter_summary: dict[str, Any] = {"skipped": True}
    if args.compile_with_openrouter and raw_pages and os.environ.get("OPENROUTER_API_KEY"):
        from scripts.ft_meta.openrouter_frontier_compiler import (  # noqa: PLC0415
            OpenRouterBudgetLedger,
            compile_textbook_rl_item,
        )

        or_ledger = OpenRouterBudgetLedger(max_usd=args.openrouter_max_usd)
        or_key = os.environ["OPENROUTER_API_KEY"]

        def _compile_one(page: dict[str, Any]) -> dict[str, Any] | None:
            if not or_ledger.can_spend(0.01):
                return None
            try:
                return compile_textbook_rl_item(
                    page["markdown"],
                    source_url=page["url"],
                    domain=page["stream"],
                    published_date=page.get("published_date"),
                    api_key=or_key,
                    cache_dir=out_dir / "openrouter_cache",
                    ledger=or_ledger,
                )
            except Exception:
                return None

        with ThreadPoolExecutor(max_workers=max(1, min(int(args.max_workers), 6))) as pool:
            for item in pool.map(_compile_one, raw_pages):
                if item is not None:
                    compiled_rows.append(item)
        openrouter_summary = or_ledger.summary()

    all_rows = (
        web_rows
        + compiled_rows
        + generate_atem_tool_dag_tasks(args.n_atem, seed=args.seed)
        + generate_formal_logic_sat_tasks(args.n_logic, seed=args.seed + 1)
        + generate_deepsearch_grounding_tasks(deepsearch_docs, args.n_deepsearch, seed=args.seed + 2)
        + generate_full_ifeval_25_tasks(args.n_ifeval, topics=topic_seeds or None, seed=args.seed + 3)
    )
    raw_path = out_dir / "v8_broad_raw.jsonl"
    raw_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8")

    shortlist_count = 0
    if args.audit_sealed or (args.sealed_cache and Path(args.sealed_cache).exists()):
        auditor = (
            ContaminationAuditor.from_sealed_cache(Path(args.sealed_cache))
            if (args.sealed_cache and Path(args.sealed_cache).exists())
            else ContaminationAuditor.from_sealed_benchmarks(include_extended=True)
        )
        clean_path = out_dir / "v8_broad_clean.jsonl"
        audit_rep = auditor.audit_jsonl(raw_path, gram5_threshold=0.30, scrub_output=clean_path)
        with clean_path.open("r", encoding="utf-8") as fh:
            clean_rows = [json.loads(ln) for ln in fh if ln.strip()]
        shortlist = auditor.shortlist_semantic_paraphrases(
            [extract_row_text(r) for r in clean_rows], cosine_threshold=0.42, top_k=200
        )
        shortlist_count = len(shortlist)
        if shortlist:
            (out_dir / "layer45_semantic_shortlist.json").write_text(json.dumps(shortlist, indent=2), encoding="utf-8")
    else:
        audit_rep = {"skipped": True, "note": "Pass --audit_sealed or --sealed_cache for 4.5-layer firewall."}
        clean_rows = all_rows

    train_rows, dev_rows = split_disjoint_train_dev_val(
        clean_rows, dev_val_fraction=args.dev_val_fraction, seed=args.seed
    )
    isolation = verify_split_isolation(train_rows, dev_rows)
    if not isolation["isolated"]:
        raise RuntimeError(f"Train/Dev-Val isolation gate failed: {isolation}")
    (out_dir / "v8_train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8"
    )
    (out_dir / "v8_dev_val.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in dev_rows) + "\n", encoding="utf-8"
    )
    manifest = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "knowledge_cutoff": MUSE_GLIMMER_KNOWLEDGE_CUTOFF,
        "web_raw_pages": len(raw_pages),
        "web_deepsearch_docs": len(deepsearch_docs),
        "openrouter_compiled_rows": len(compiled_rows),
        "total_clean_rows": len(clean_rows),
        "deduplicated_rows": len(train_rows) + len(dev_rows),
        "train_rows": len(train_rows),
        "dev_val_rows": len(dev_rows),
        "layer45_shortlist_pairs": shortlist_count,
        "split_isolation": isolation,
        "credit_ledger": ledger.summary(),
        "openrouter_ledger": openrouter_summary,
        "audit": audit_rep,
    }
    (out_dir / "v8_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
