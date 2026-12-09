#!/usr/bin/env python
"""Massive-scale Local-PC Tavily (include_raw_content='markdown') + Firecrawl-PDF-fallback harvester across all 7
capability streams (2,600+ systematic non-overlapping queries, thread-safe credit budgets, paywall rejection,
resumable JSONL checkpointing, and 24-split 53,133-item RTX 3090 contamination firewall)."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from scripts.ft_meta.audit_contamination import ContaminationAuditor, is_post_cutoff_date
from scripts.ft_meta.build_v8_broad_corpus import (
    CreditBudgetLedger,
    _extract_doc_snippet_from_markdown,
    is_text_self_contained,
)
from scripts.ft_meta.crawl_frontier_science import (
    extract_fykos_problems,
    extract_verifiable_items,
    firecrawl_scrape,
)

# Reject paywalled homework mills & low-signal aggregators before wasting extraction/compilation budget.
BLOCKED_DOMAINS: frozenset[str] = frozenset(
    {
        "chegg.com",
        "coursehero.com",
        "quizlet.com",
        "brainly.com",
        "numerade.com",
        "bartleby.com",
        "studocu.com",
        "scribd.com",
        "gauthmath.com",
        "cheggindia.com",
        "toppr.com",
        "doubtnut.com",
        "youtube.com",
        "tiktok.com",
        "facebook.com",
        "instagram.com",
        "pinterest.com",
        "reddit.com",
    }
)

_CLEAN_TOPIC_REJECT_RE = re.compile(
    r"(\.pdf|http|problem\s*set|solutions?|exam|benchmark|github|release\s*notes|exercises|ipho|opho|fykos|usnco|8\.0|18\.0)",
    flags=re.IGNORECASE,
)


def is_blocked_url(url: str) -> bool:
    """Reject paywalled homework mills and social video sites before extraction or Firecrawl fallback."""
    m = re.match(r"^https?://([^/]+)", (url or "").strip().lower())
    if not m:
        return True
    host = m.group(1)
    return any(host == dom or host.endswith("." + dom) for dom in BLOCKED_DOMAINS)


def build_massive_tavily_query_bank() -> list[tuple[str, str]]:
    """Build a deterministic, zero-duplicate combinatorial matrix of 2,400+ high-signal queries across all 7 streams."""
    queries: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _add(stream: str, q: str) -> None:
        norm = re.sub(r"\s+", " ", q).strip()
        low = norm.lower()
        if norm and low not in seen:
            seen.add(low)
            queries.append((stream, norm))

    # Stream 1: Post-cutoff & Frontier STEM / Olympiads (~600 queries)
    stem_sources = (
        "FYKOS Physics Brawl Online",
        "Online Physics Olympiad OPhO",
        "Physics Cup",
        "IPhO theoretical",
        "USAPhO",
        "BPhO British Physics Olympiad",
        "IChO Chemistry Olympiad",
        "USNCO Chemistry",
        "UKChO Chemistry",
        "IBO Biology Olympiad",
        "OpenStax University Physics",
        "OpenStax Chemistry 2e",
        "OpenStax Astronomy",
        "LibreTexts Physical Chemistry",
        "LibreTexts Classical Mechanics",
        "LibreTexts Electromagnetism",
        "LibreTexts Quantum Mechanics",
        "LibreTexts Thermodynamics",
        "LibreTexts Statistical Mechanics",
        "MIT OpenCourseWare 8.01 8.02",
        "MIT OpenCourseWare 8.04 8.05",
        "MIT OpenCourseWare 5.60 thermodynamics",
        "MIT OpenCourseWare 18.03 differential equations",
        "MIT OpenCourseWare 18.05 probability",
        "MIT OpenCourseWare 18.06 linear algebra",
        "Putnam mathematics competition",
        "HMMT Harvard MIT Math Tournament",
        "Stanford Math Tournament SMT",
        "PUMaC Princeton Math Competition",
        "Rosalind bioinformatics algorithm",
    )
    stem_topics = (
        "2025 quantitative problem solution numerical answer",
        "2026 quantitative problem solution numerical answer",
        "worked exercise exact answer derivation",
        "conservation energy momentum problem solution",
        "entropy equilibrium kinetics calculation solution",
        "eigenvalue probability combinatorics worked solution",
        "optics wave interference circuit calculation answer",
        "relativity quantum tunneling orbital calculation answer",
        "differential equation boundary value problem solution",
        "asymptotics number theory modular arithmetic solution",
        "electrostatics magnetostatics induction worked problem",
        "fluid mechanics elasticity oscillation numerical problem",
        "stoichiometry electrochemistry titration numerical answer",
        "acid base buffer solubility product worked exercise",
        "genetics population Hardy Weinberg quantitative problem",
        "enzyme kinetics Michaelis Menten calculation solution",
        "graph theory recurrence generating function solution",
        "inequality optimization calculus multivariable solution",
        "matrix determinant spectral decomposition worked exercise",
        "Bayes theorem Markov chain expectation worked problem",
    )
    for src, top in itertools.product(stem_sources, stem_topics):
        _add("stem_olympiad_2026", f"{src} {top}")

    # Stream 2: Real-World Systems Code & Algorithmic Edge Cases (~420 queries)
    code_domains = (
        "Python 3.13 Python 3.14",
        "SQLite PostgreSQL window functions CTE",
        "POSIX regex backtracking parser",
        "Python asyncio concurrency lock deadlock",
        "dynamic programming bitmask interval",
        "graph shortest path Dijkstra Bellman-Ford",
        "network flow Dinic max-flow min-cut",
        "segment tree Fenwick binary indexed tree",
        "computational geometry convex hull sweep line",
        "string algorithms KMP Z-function suffix array",
        "number theory NTT FFT modular inverse",
        "IEEE 754 floating point numerical stability",
        "recursive descent parser AST evaluator",
        "LRU cache B-tree skip list lock-free queue",
        "topological sort Tarjan strongly connected components",
        "trie Aho-Corasick automaton pattern matching",
        "minimum spanning tree Union-Find DSU rollback",
        "matrix exponentiation linear recurrence Python",
        "streaming algorithms Bloom filter HyperLogLog",
        "Linux awk jq sed pipeline edge cases",
        "cryptographic hash HMAC constant-time comparison",
    )
    code_angles = (
        "algorithmic implementation edge cases Python test suite",
        "subtle corner cases bug fix unit tests",
        "2026 benchmark reference implementation complexity",
        "property-based testing invariants fuzzing examples",
        "empty input overflow boundary condition verification",
        "time memory optimization exact output examples",
        "state machine error handling specification Python",
        "concurrency race condition deterministic reproduction",
        "serialization parsing malformed input edge cases",
        "canonical algorithm proof counterexample test cases",
        "exact SQL query output NULL duplicate edge cases",
        "interval merging scheduling greedy proof counterexample",
        "monotonic stack deque sliding window edge cases",
        "binary search on answer precision termination proof",
        "tree centroid decomposition LCA binary lifting Python",
        "meet in the middle branch and bound exact solver",
        "Gaussian elimination modular linear system Python",
        "Chinese remainder theorem Garner algorithm Python",
        "persistent data structure immutable versioning Python",
        "backtracking pruning exact cover dancing links Python",
    )
    for dom, ang in itertools.product(code_domains, code_angles):
        _add("systems_code_2026", f"{dom} {ang}")

    # Stream 3: Real OpenAPI 3.1 / MCP / Cloud / SDK Tool Schemas (~300 queries)
    tool_apis = (
        "OpenAPI 3.1 specification",
        "Model Context Protocol MCP 2026",
        "JSON-RPC 2.0 protocol",
        "Stripe REST API idempotency",
        "GitHub REST API pagination",
        "Kubernetes API deployment scaling",
        "Cloudflare Workers KV R2 API",
        "AWS S3 SQS DynamoDB API",
        "Slack Web API rate limit",
        "Twilio messaging webhook API",
        "Prometheus PromQL HTTP API",
        "Elasticsearch query DSL API",
        "GraphQL specification error extensions",
        "OAuth 2.1 PKCE token exchange",
        "gRPC status codes retry policy",
        "PostgreSQL wire protocol transaction",
        "Redis RESP3 streams consumer group",
        "OpenTelemetry OTLP trace span schema",
        "Docker Engine API container lifecycle",
        "HuggingFace Hub REST API endpoints",
    )
    tool_specs = (
        "JSON schema parameters required fields examples",
        "HTTP 429 retry-after backoff error handling",
        "cursor pagination next_token response schema",
        "422 validation error response recovery workflow",
        "idempotency key conflict 409 retry specification",
        "multi-step tool call orchestration state transitions",
        "structured output schema strict validation rules",
        "batch endpoint partial failure error codes",
        "authentication scope permission 403 error schema",
        "rate limit quota headers remaining reset timestamp",
        "webhook signature verification payload schema",
        "streaming server-sent events chunk format",
        "filter sort query parameters syntax examples",
        "conditional update ETag optimistic concurrency 412",
        "resource lifecycle create patch delete schema",
    )
    for api, spec in itertools.product(tool_apis, tool_specs):
        _add("atem_tool_schemas", f"{api} {spec}")

    # Stream 4: Strictly Post-Cutoff 2026+ Multi-Doc DeepSearch & Citation Grounding (~500 queries)
    ds_subjects = (
        "arXiv 2026 reinforcement learning verifiable rewards RLVR",
        "arXiv 2026 self-distillation SDPO on-policy reasoning",
        "arXiv 2026 speculative decoding block diffusion DFlash",
        "arXiv 2026 vision language model grounding hallucination",
        "arXiv 2026 calibration ECE uncertainty estimation LLM",
        "arXiv 2026 long context sliding window NoPE attention",
        "arXiv 2026 mixture of experts routing quantization FP8",
        "arXiv 2026 agentic tool use error recovery benchmark",
        "arXiv 2026 mechanistic interpretability sparse autoencoder",
        "arXiv 2026 alignment reward hacking oversight",
        "IETF RFC published 2026 protocol specification",
        "NIST 2026 post-quantum cryptography AI standard",
        "W3C WHATWG 2026 web platform specification update",
        "PyTorch 2026 release notes compiler attention benchmarks",
        "vLLM SGLang 2026 release notes serving throughput",
        "NVIDIA Blackwell CUDA Triton 2026 kernel benchmarks",
        "Nature 2026 quantitative physics materials climate findings",
        "Science 2026 quantitative biology energy chemistry findings",
        "Federal Reserve ECB IMF 2026 macroeconomic statistics report",
        "IEA IPCC 2026 global energy grid renewable capacity report",
        "NASA ESA 2026 space mission orbital telemetry findings",
        "WHO Lancet 2026 clinical trial quantitative outcomes",
        "Linux kernel 2026 release notes scheduler filesystem benchmarks",
        "Python 3.14 Rust Go 2026 release notes performance benchmarks",
        "EU US 2026 AI governance semiconductor policy figures",
    )
    ds_facets = (
        "quantitative metrics table results March April 2026",
        "quantitative metrics table results May June 2026",
        "quantitative metrics table results July August 2026",
        "quantitative metrics table results September October 2026",
        "quantitative metrics table results November December 2026",
        "exact parameters latency throughput accuracy numbers 2026",
        "ablation comparison baseline improvement percentage 2026",
        "official specification constraints limits thresholds 2026",
        "breaking changes migration requirements statistics 2026",
        "empirical evaluation failure modes error rates 2026",
        "scaling law compute FLOPs memory bandwidth measurements 2026",
        "regional breakdown growth rate gigawatts terawatts 2026",
        "confidence interval p-value sample size methodology 2026",
        "hardware utilization HBM bandwidth tokens per second 2026",
        "security vulnerability CVE mitigation timeline 2026",
        "open-weight model architecture layer count context length 2026",
        "cost efficiency dollar per million tokens comparison 2026",
        "long-horizon evaluation multi-step success rate 2026",
        "environmental impact energy consumption emissions data 2026",
        "standardization compliance audit criteria metrics 2026",
    )
    for subj, fac in itertools.product(ds_subjects, ds_facets):
        _add("deepsearch_post_cutoff", f"{subj} {fac}")

    # Stream 5: Non-STEM Analytical, Finance, Econ, Law & Formal Logic (~360 queries)
    nonstem_fields = (
        "OpenStax Principles of Macroeconomics",
        "OpenStax Principles of Microeconomics",
        "CFA quantitative methods time value money",
        "CFA fixed income bond duration convexity",
        "CFA derivatives Black-Scholes put-call parity",
        "CFA portfolio management Sharpe ratio CAPM",
        "actuarial mathematics survival probability annuity",
        "MIT OpenCourseWare game theory Nash equilibrium",
        "mechanism design auction theory VCG revenue equivalence",
        "Stanford Encyclopedia of Philosophy modal formal logic",
        "Stanford Encyclopedia of Philosophy decision theory paradox",
        "econometrics instrumental variables difference-in-differences",
        "corporate finance DCF WACC valuation reconciliation",
        "financial accounting balance sheet cash flow statement",
        "operations research linear programming simplex duality",
        "queueing theory Little law M/M/1 arrival service rate",
        "antitrust economics SSNIP HHI market concentration",
        "constitutional administrative statutory interpretation",
    )
    nonstem_angles = (
        "worked quantitative problem step by step numerical answer",
        "exact calculation exercise with verified answer",
        "mixed strategy payoff matrix equilibrium calculation",
        "elasticity surplus deadweight loss numerical problem",
        "GDP CPI multiplier inflation quantitative exercise",
        "yield to maturity Macaulay duration numerical example",
        "arbitrage free pricing binomial tree worked problem",
        "expected utility risk aversion certainty equivalent problem",
        "propositional predicate logic truth table countermodel",
        "Bayesian updating conditional probability worked exercise",
        "shadow price dual constraint sensitivity numerical example",
        "present value internal rate of return calculation exercise",
        "variance covariance portfolio weight optimization problem",
        "hypothesis testing power confidence interval numerical problem",
        "marginal cost monopoly Cournot Bertrand equilibrium calculation",
        "comparative advantage opportunity cost trade numerical exercise",
        "contract damages restitution statutory rule application case",
        "tax incidence fiscal multiplier numerical worked example",
        "inventory EOQ safety stock newsvendor model calculation",
        "causal graph backdoor adjustment Simpson paradox example",
    )
    for fld, ang in itertools.product(nonstem_fields, nonstem_angles):
        _add("nonstem_analytical", f"{fld} {ang}")

    # Stream 6: Diverse Real-World 2026 Prose Topics for 25/25 IFEval (~240 queries)
    if_domains = (
        "high-voltage DC submarine power cables engineering",
        "acoustic metamaterials aerospace noise reduction",
        "desalination reverse osmosis membrane fouling",
        "industrial precision fermentation biomanufacturing",
        "high-speed rail signaling ETCS dispatch optimization",
        "urban district heating geothermal heat pumps",
        "archaeological radiocarbon calibration dendrochronology",
        "maritime autonomous vessel collision avoidance",
        "coastal mangrove wetland storm surge hydrology",
        "computational historical linguistics sound shifts",
        "museum pigment spectroscopy art conservation",
        "solid-state sodium-ion battery cathode chemistry",
        "air traffic control arrival sequencing meteorology",
        "precision agriculture drip irrigation soil sensing",
        "timber mass-laminated tall building seismic engineering",
        "cryogenic liquid hydrogen aviation tank insulation",
    )
    if_angles = (
        "2026 overview technical tradeoffs",
        "2026 case study deployment challenges",
        "2026 engineering standards safety architecture",
        "2026 economic cost lifecycle comparison",
        "2026 maintenance reliability failure analysis",
        "2026 regulatory policy international treaties",
        "2026 environmental resilience adaptation",
        "2026 materials durability performance",
        "2026 scaling supply chain bottlenecks",
        "2026 historical evolution modern methods",
        "2026 sensor diagnostics monitoring systems",
        "2026 regional infrastructure projects",
        "2026 efficiency thermodynamic limits",
        "2026 operational workflow best practices",
        "2026 public health community impact",
    )
    for dom, ang in itertools.product(if_domains, if_angles):
        _add("ifeval_topic_seeds", f"{dom} {ang}")

    # Stream 7: Post-Cutoff 2026+ Factual Calibration & Unanswerable Probes (~200 queries)
    cal_subjects = (
        "2026 Nobel Fields Abel Turing prize winners announcements",
        "2026 orbital rocket launches spacecraft milestones",
        "2026 open-weight AI model release specifications",
        "2026 global solar wind nuclear power capacity statistics",
        "2026 semiconductor 2nm foundry fab production dates",
        "2026 major international treaty climate agreement figures",
        "2026 biomedical gene therapy FDA EMA approvals",
        "2026 supercomputer TOP500 exascale Linpack records",
        "2026 particle physics fusion reactor Q-factor records",
        "2026 central bank interest rate GDP growth official figures",
    )
    cal_angles = (
        "official press release exact dates numbers 2026",
        "verified statistics report February March 2026",
        "verified statistics report April May 2026",
        "verified statistics report June July 2026",
        "verified statistics report August September 2026",
        "verified statistics report October November 2026",
        "quantitative comparison table official metrics 2026",
        "technical datasheet specifications parameters 2026",
        "annual summary verified milestone numbers 2026",
        "peer-reviewed primary source quantitative record 2026",
        "exact capacity throughput budget figures 2026",
        "confirmed launch date payload mass orbit 2026",
        "benchmark score parameter count context window 2026",
        "clinical efficacy sample size primary endpoint 2026",
        "official agency audit report final statistics 2026",
        "confirmed record value measurement uncertainty 2026",
        "signed signatories effective date target quota 2026",
        "quarterly economic bulletin exact percentages 2026",
        "laboratory experimental measurement verified result 2026",
        "hardware specifications clock memory bandwidth 2026",
    )
    for subj, ang in itertools.product(cal_subjects, cal_angles):
        _add("calibration_post_cutoff_2026", f"{subj} {ang}")

    return queries


def tavily_search_with_markdown(
    query: str,
    *,
    api_key: str,
    max_results: int = 8,
    include_raw_content: bool = True,
    timeout: float = 45.0,
    max_retries: int = 4,
) -> list[dict[str, Any]]:
    """Query Tavily advanced search returning full markdown ``raw_content`` in 2 Tavily credits (0 Firecrawl cost!)."""
    payload: dict[str, Any] = {
        "api_key": api_key,
        "query": query,
        "search_depth": "advanced",
        "max_results": int(max_results),
        "include_raw_content": "markdown" if include_raw_content else False,
    }
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(max_retries):
        req = urllib.request.Request(
            "https://api.tavily.com/search",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return list(body.get("results") or [])
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                time.sleep(2.5 * (attempt + 1))
                continue
            raise
        except Exception:
            if attempt + 1 < max_retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    return []


def run_massive_local_harvest(
    *,
    output_dir: Path,
    tavily_key: str,
    firecrawl_key: str | None = None,
    sealed_cache: Path | None = None,
    max_tavily_credits: int = 6000,
    max_firecrawl_credits: int = 400,
    max_results_per_query: int = 8,
    max_workers: int = 12,
    streams_filter: set[str] | None = None,
    seed: int = 2026,
) -> dict[str, Any]:
    """Execute massive concurrent Local-PC Tavily full-markdown harvesting + Firecrawl PDF fallback + 24-split audit."""
    import random  # noqa: PLC0415

    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    tavily_cache = output_dir / "tavily_md_cache"
    tavily_cache.mkdir(parents=True, exist_ok=True)
    fc_cache = output_dir / "firecrawl_pdf_cache"
    fc_cache.mkdir(parents=True, exist_ok=True)

    query_bank = build_massive_tavily_query_bank()
    if streams_filter:
        query_bank = [(s, q) for s, q in query_bank if s in streams_filter]
    # Interleave across streams cleanly so any credit budget covers ALL 7 streams proportionally!
    by_stream: dict[str, list[str]] = {}
    for s, q in query_bank:
        by_stream.setdefault(s, []).append(q)
    rng = random.Random(seed)
    for qs in by_stream.values():
        rng.shuffle(qs)
    interleaved: list[tuple[str, str]] = []
    stream_names = sorted(by_stream)
    max_len = max((len(v) for v in by_stream.values()), default=0)
    for idx in range(max_len):
        for s in stream_names:
            if idx < len(by_stream[s]):
                interleaved.append((s, by_stream[s][idx]))

    ledger = CreditBudgetLedger(
        max_tavily_credits=max_tavily_credits,
        max_firecrawl_credits=max_firecrawl_credits,
    )
    auditor = (
        ContaminationAuditor.from_sealed_cache(sealed_cache) if (sealed_cache and sealed_cache.exists()) else None
    )

    seen_urls: set[str] = set()
    url_lock = threading.Lock()
    docs_path = output_dir / "massive_raw_docs.jsonl"
    items_path = output_dir / "massive_extracted_items.jsonl"
    ds_docs_path = output_dir / "massive_deepsearch_docs.jsonl"
    topics_path = output_dir / "massive_ifeval_topics.txt"

    raw_docs: list[dict[str, Any]] = []
    extracted_items: list[dict[str, Any]] = []
    deepsearch_docs: list[dict[str, str]] = []
    clean_topics: list[str] = []
    pdf_fallback_urls: list[tuple[str, str, str, str | None]] = []
    counts_by_stream: dict[str, int] = {}
    blocked_cnt = 0
    post_cutoff_docs = 0

    def _run_query(pair: tuple[str, str]) -> tuple[str, str, list[dict[str, Any]]]:
        stream, query = pair
        q_hash = hashlib.sha256(f"{query}|{max_results_per_query}|md".encode()).hexdigest()[:24]
        q_file = tavily_cache / f"{q_hash}.json"
        if q_file.exists():
            return stream, query, json.loads(q_file.read_text(encoding="utf-8"))
        if not ledger.try_reserve_tavily(2):
            return stream, query, []
        try:
            res = tavily_search_with_markdown(
                query,
                api_key=tavily_key,
                max_results=max_results_per_query,
                include_raw_content=True,
            )
        except Exception:
            with ledger._lock:
                ledger.tavily_used = max(0, ledger.tavily_used - 2)
            return stream, query, []
        q_file.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        ledger.record_tavily(query, len(res), cost=2, already_reserved=True)
        return stream, query, res

    # Limit submitted queries cleanly to budget capacity (+ cached queries already on disk).
    max_queries = min(len(interleaved), max(1, max_tavily_credits // 2) + len(list(tavily_cache.glob("*.json"))))
    active_queries = interleaved[:max_queries]

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, 16))) as pool:
        futs = [pool.submit(_run_query, pair) for pair in active_queries]
        done_q = 0
        for fut in as_completed(futs):
            done_q += 1
            stream, _query, results = fut.result()
            if done_q % 100 == 0:
                print(
                    f"[massive-tavily] {done_q}/{len(active_queries)} queries | "
                    f"tavily={ledger.tavily_used}/{ledger.max_tavily_credits} | "
                    f"docs={len(raw_docs)} items={len(extracted_items)} ds={len(deepsearch_docs)} "
                    f"topics={len(clean_topics)} ({round(time.time() - t0, 1)}s)",
                    flush=True,
                )
            for res in results:
                url = str(res.get("url") or "").strip()
                title = str(res.get("title") or "").strip()
                pub_date = str(res.get("published_date") or "").strip() or None
                snippet = str(res.get("content") or "").strip()
                md = str(res.get("raw_content") or "").strip()

                if stream == "ifeval_topic_seeds" and title:
                    clean_t = re.sub(r"\s+", " ", title.split("|")[0].split(" - ")[0]).strip()
                    if (
                        20 <= len(clean_t) <= 90
                        and " " in clean_t
                        and not _CLEAN_TOPIC_REJECT_RE.search(clean_t)
                        and not any(ch in clean_t for ch in "_/\\")
                    ):
                        clean_topics.append(clean_t)

                if not url or is_blocked_url(url):
                    blocked_cnt += 1
                    continue
                with url_lock:
                    if url in seen_urls:
                        continue
                    seen_urls.add(url)

                if len(md) < 300:
                    # Queue ONLY high-value PDF/STEM/DeepSearch URLs with missing raw_content for Firecrawl fallback!
                    if (
                        firecrawl_key
                        and stream in ("stem_olympiad_2026", "deepsearch_post_cutoff", "nonstem_analytical")
                        and is_text_self_contained(snippet)
                    ):
                        pdf_fallback_urls.append((stream, url, title, pub_date))
                    continue

                if not is_text_self_contained(md[:2500]):
                    ledger.record_pre_scrape_rejection()
                    continue

                post_ok = is_post_cutoff_date(pub_date)
                if post_ok:
                    post_cutoff_docs += 1
                counts_by_stream[stream] = counts_by_stream.get(stream, 0) + 1
                raw_docs.append(
                    {
                        "stream": stream,
                        "url": url,
                        "title": title[:200],
                        "published_date": pub_date,
                        "post_cutoff_verified": post_ok,
                        "markdown": md[:20000],
                    }
                )
                if stream in ("deepsearch_post_cutoff", "calibration_post_cutoff_2026"):
                    ds_card = _extract_doc_snippet_from_markdown(
                        url=url, title=title, markdown=md, published_date=pub_date
                    )
                    if ds_card is not None:
                        deepsearch_docs.append(ds_card)
                extracted = (
                    extract_fykos_problems(md, domain=stream, source_url=url)
                    if "fykos" in url.lower() or "physicsbrawl" in url.lower()
                    else extract_verifiable_items(md, domain=stream, source_url=url)
                )
                for item in extracted:
                    prob = str(item.get("problem") or "")
                    if not is_text_self_contained(prob):
                        continue
                    if auditor is not None and auditor.check_text(prob, gram5_threshold=0.30)["contaminated"]:
                        continue
                    item["published_date"] = pub_date
                    item["post_cutoff_verified"] = post_ok
                    item["split_group"] = f"web_url:{hashlib.sha256(url.encode()).hexdigest()[:16]}"
                    extracted_items.append(item)

    # Firecrawl Precision Fallback strictly for PDF/JS URLs where Tavily returned no raw_content
    if firecrawl_key and pdf_fallback_urls and max_firecrawl_credits > 0:

        def _fc_one(entry: tuple[str, str, str, str | None]) -> dict[str, Any] | None:
            st_name, url, title, pub_date = entry
            if not ledger.try_reserve_firecrawl(1):
                return None
            try:
                page = firecrawl_scrape(url, api_key=firecrawl_key, cache_dir=fc_cache, delay_sec=0.1)
            except Exception:
                ledger.refund_firecrawl(1, cached=False)
                return None
            ledger.record_firecrawl(url, cached=bool(page.get("_cached")), cost=1, already_reserved=True)
            md = str(page.get("markdown") or "").strip()
            if len(md) < 300 or not is_text_self_contained(md[:2500]):
                return None
            return {
                "stream": st_name,
                "url": url,
                "title": title[:200],
                "published_date": pub_date,
                "post_cutoff_verified": is_post_cutoff_date(pub_date),
                "markdown": md[:20000],
                "via_firecrawl_fallback": True,
            }

        with ThreadPoolExecutor(max_workers=6) as fc_pool:
            for rec in fc_pool.map(_fc_one, pdf_fallback_urls[: max_firecrawl_credits + 50]):
                if rec is None:
                    continue
                raw_docs.append(rec)
                counts_by_stream[rec["stream"]] = counts_by_stream.get(rec["stream"], 0) + 1
                if rec["stream"] in ("deepsearch_post_cutoff", "calibration_post_cutoff_2026"):
                    ds_card = _extract_doc_snippet_from_markdown(
                        url=rec["url"],
                        title=rec["title"],
                        markdown=rec["markdown"],
                        published_date=rec["published_date"],
                    )
                    if ds_card is not None:
                        deepsearch_docs.append(ds_card)
                for item in extract_verifiable_items(rec["markdown"], domain=rec["stream"], source_url=rec["url"]):
                    prob = str(item.get("problem") or "")
                    if is_text_self_contained(prob) and (
                        auditor is None or not auditor.check_text(prob, gram5_threshold=0.30)["contaminated"]
                    ):
                        item["published_date"] = rec["published_date"]
                        item["post_cutoff_verified"] = rec["post_cutoff_verified"]
                        item["split_group"] = f"web_url:{hashlib.sha256(rec['url'].encode()).hexdigest()[:16]}"
                        extracted_items.append(item)

    # Persist deduplicated outputs cleanly to disk
    docs_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in raw_docs) + ("\n" if raw_docs else ""), encoding="utf-8"
    )
    items_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in extracted_items) + ("\n" if extracted_items else ""),
        encoding="utf-8",
    )
    ds_docs_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in deepsearch_docs) + ("\n" if deepsearch_docs else ""),
        encoding="utf-8",
    )
    uniq_topics = list(dict.fromkeys(clean_topics))
    topics_path.write_text("\n".join(uniq_topics) + ("\n" if uniq_topics else ""), encoding="utf-8")

    manifest = {
        "query_bank_total": len(query_bank),
        "queries_executed": len(active_queries),
        "unique_urls_seen": len(seen_urls),
        "blocked_urls_rejected": blocked_cnt,
        "raw_markdown_docs": len(raw_docs),
        "post_cutoff_verified_docs": post_cutoff_docs,
        "extracted_verified_items": len(extracted_items),
        "deepsearch_doc_cards": len(deepsearch_docs),
        "clean_ifeval_topics": len(uniq_topics),
        "docs_by_stream": counts_by_stream,
        "credit_ledger": ledger.summary(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (output_dir / "massive_harvest_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Massive Local-PC Tavily (raw_content markdown) + Firecrawl PDF harvester."
    )
    p.add_argument("--output_dir", required=True)
    p.add_argument("--sealed_cache", default=None)
    p.add_argument("--max_tavily_credits", type=int, default=6000)
    p.add_argument("--max_firecrawl_credits", type=int, default=400)
    p.add_argument("--max_results_per_query", type=int, default=8)
    p.add_argument("--max_workers", type=int, default=12)
    p.add_argument("--streams", default=None, help="Optional comma-separated subset of streams.")
    p.add_argument("--seed", type=int, default=2026)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    t_key = os.environ.get("TAVILY_API_KEY")
    if not t_key:
        raise RuntimeError("TAVILY_API_KEY env var is required.")
    streams = {s.strip() for s in args.streams.split(",") if s.strip()} if args.streams else None
    run_massive_local_harvest(
        output_dir=Path(args.output_dir),
        tavily_key=t_key,
        firecrawl_key=os.environ.get("FIRECRAWL_API_KEY"),
        sealed_cache=Path(args.sealed_cache) if args.sealed_cache else None,
        max_tavily_credits=args.max_tavily_credits,
        max_firecrawl_credits=args.max_firecrawl_credits,
        max_results_per_query=args.max_results_per_query,
        max_workers=args.max_workers,
        streams_filter=streams,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
