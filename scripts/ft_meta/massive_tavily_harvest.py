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
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.ft_meta.audit_contamination import (  # noqa: E402
    ContaminationAuditor,
    is_blocked_benchmark_source_url,  # noqa: E402
    is_post_cutoff_date,
)
from scripts.ft_meta.build_v8_broad_corpus import (  # noqa: E402
    CreditBudgetLedger,
    _extract_doc_snippet_from_markdown,
    is_text_self_contained,
)
from scripts.ft_meta.crawl_frontier_science import (  # noqa: E402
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
    """Reject paywalled homework mills, social video sites, and benchmark/contest mirrors before harvesting."""
    m = re.match(r"^https?://([^/]+)", (url or "").strip().lower())
    if not m:
        return True
    if is_blocked_benchmark_source_url(url):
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

    # Stream 1: Post-Cutoff & Frontier STEM / Olympiads (~4,500+ queries across 2025-2026 global competitions & textbooks)
    stem_sources = (
        "FYKOS Physics Brawl Online",
        "Online Physics Olympiad OPhO",
        "Physics Cup",
        "IPhO International Physics Olympiad theoretical",
        "APhO Asian Physics Olympiad",
        "EuPhO European Physics Olympiad",
        "USAPhO",
        "BPhO British Physics Olympiad",
        "CAP Canadian Association of Physicists Prize Exam",
        "INPhO Indian National Physics Olympiad",
        "IChO International Chemistry Olympiad",
        "USNCO Chemistry Olympiad",
        "UKChO Chemistry Olympiad",
        "IBO International Biology Olympiad",
        "USABO Biology Olympiad",
        "IOAA International Olympiad Astronomy Astrophysics",
        "IESO Earth Science Olympiad",
        "OpenStax University Physics Volume 1",
        "OpenStax University Physics Volume 2",
        "OpenStax University Physics Volume 3",
        "OpenStax Chemistry 2e",
        "OpenStax Organic Chemistry",
        "OpenStax Astronomy 2e",
        "OpenStax Calculus Volume 3",
        "LibreTexts Physical Chemistry",
        "LibreTexts Analytical Chemistry",
        "LibreTexts Inorganic Chemistry",
        "LibreTexts Classical Mechanics",
        "LibreTexts Electromagnetism",
        "LibreTexts Quantum Mechanics",
        "LibreTexts Thermodynamics",
        "LibreTexts Statistical Mechanics",
        "LibreTexts Nuclear Particle Physics",
        "LibreTexts Optics Photonics",
        "LibreTexts Solid State Physics",
        "MIT OpenCourseWare 8.01 8.02 physics",
        "MIT OpenCourseWare 8.03 vibrations waves",
        "MIT OpenCourseWare 8.04 8.05 quantum",
        "MIT OpenCourseWare 8.044 statistical physics",
        "MIT OpenCourseWare 5.60 thermodynamics kinetics",
        "MIT OpenCourseWare 18.03 differential equations",
        "MIT OpenCourseWare 18.05 probability statistics",
        "MIT OpenCourseWare 18.06 linear algebra",
        "MIT OpenCourseWare 18.100 real analysis",
        "MIT OpenCourseWare 18.404 theory computation",
        "MIT OpenCourseWare 18.701 abstract algebra",
        "Putnam mathematics competition",
        "HMMT Harvard MIT Math Tournament",
        "Stanford Math Tournament SMT",
        "PUMaC Princeton Math Competition",
        "CMIMC Carnegie Mellon Math Competition",
        "BMT Berkeley Math Tournament",
        "IMO Shortlist combinatorics number theory",
        "EGMO European Girls Mathematical Olympiad",
        "BMO British Mathematical Olympiad",
        "USAMO USAJMO",
        "RMM Romanian Master of Mathematics",
        "IMC International Mathematics Competition University",
        "Project Euler quantitative algorithm",
        "Rosalind bioinformatics algorithm",
        "Caltech Ph1 Ph2 Ph12 physics problem set",
        "Cambridge Part IA IB mathematical tripos",
        "Oxford Physics prelims problem sheet",
        "ETH Zurich theoretical physics exercise",
        "Berkeley Physics 7A 7B 110A 137A problem set",
        "Stanford Physics 41 43 120 130 problem set",
        "Harvard Physics 15a 15b 143a problem set",
        "Princeton Physics 105 208 305 problem set",
        "Feynman Lectures physics exercises solutions",
        "Irodov general physics worked problems",
        "Krotov physics olympiad solutions",
        "Morin classical mechanics worked problems",
        "Griffiths electrodynamics quantum mechanics worked",
        "Atkins physical chemistry worked quantitative",
        "McQuarrie statistical mechanics worked problems",
    )
    stem_topics = (
        "2025 quantitative problem solution numerical answer",
        "2026 quantitative problem solution numerical answer",
        "2024 2025 worked exercise exact answer derivation",
        "conservation energy momentum collision problem solution",
        "Lagrangian Hamiltonian mechanics normal modes solution",
        "entropy equilibrium kinetics calculation solution",
        "eigenvalue probability combinatorics worked solution",
        "optics wave interference diffraction circuit answer",
        "special relativity Lorentz transformation calculation",
        "quantum tunneling harmonic oscillator perturbation answer",
        "differential equation boundary value Laplace solution",
        "asymptotics number theory modular arithmetic solution",
        "electrostatics magnetostatics Maxwell induction worked",
        "fluid mechanics Bernoulli elasticity oscillation numerical",
        "stoichiometry electrochemistry Nernst titration answer",
        "acid base buffer pH solubility product worked exercise",
        "genetics population Hardy Weinberg linkage calculation",
        "enzyme kinetics Michaelis Menten inhibition solution",
        "graph theory recurrence generating function solution",
        "inequality optimization multivariable calculus solution",
        "matrix determinant spectral decomposition worked",
        "Bayes theorem Markov chain expectation variance problem",
        "orbital mechanics Kepler escape velocity virial calculation",
        "nuclear decay binding energy cross section numerical",
        "ideal gas Carnot cycle heat engine efficiency solution",
        "Boltzmann partition function Fermi Dirac Bose Einstein",
        "blackbody radiation Stefan Boltzmann Wien displacement",
        "chemical thermodynamics Gibbs free energy van t Hoff",
        "reaction rate Arrhenius activation energy half life",
        "molecular orbital crystal field hybridization quantitative",
        "complex analysis contour integral residue theorem problem",
        "Fourier series transform convolution Parseval exercise",
        "Diophantine equation Pell quadratic reciprocity solution",
        "generating functions Catalan Stirling partition problem",
        "Euclidean geometry trigonometry Olympiad exact answer",
        "functional equation polynomial roots Vieta solution",
        "metric space compactness series convergence problem",
        "group theory Sylow ring field Galois theory exercise",
        "random walk martingale stopping time expectation",
        "moment generating function Poisson exponential gamma",
        "Doppler shift acoustic standing wave beat frequency",
        "gyroscope rigid body moment of inertia rolling",
        "dielectric capacitor energy density magnetic dipole",
        "RC RL RLC transient resonance impedance calculation",
        "photoelectric Compton de Broglie uncertainty numerical",
        "hydrogen atom Zeeman spin orbit fine structure",
        "black hole Schwarzschild gravitational lensing redshift",
        "stellar luminosity HR diagram parallax magnitude",
        "DNA sequence alignment dynamic programming exact score",
        "phylogenetic distance coalescent mutation rate calculation",
        "pigeonhole extremal graph Ramsey Turan exact bound",
        "inclusion exclusion derangement Burnside Polya counting",
        "Markov chain stationary distribution hitting time",
        "surface tension capillary rise viscosity Poiseuille",
        "heat conduction diffusion equation separation variables",
        "phase diagram Clausius Clapeyron Raoult colligative",
        "spectroscopy rotational vibrational NMR shift calculation",
        "crystal lattice Bragg diffraction reciprocal space",
        "superconductor Meissner Cooper pair BCS gap numerical",
        "plasma Debye length cyclotron frequency Alfven wave",
    )
    for src, top in itertools.product(stem_sources, stem_topics):
        _add("stem_olympiad_2026", f"{src} {top}")

    # Stream 2: Real-World Systems Code, Competitive Programming & Kernel/Perf Edge Cases (~3,200+ queries)
    code_domains = (
        "Python 3.13 Python 3.14 stdlib",
        "Codeforces Div1 Div2 2025 2026 editorial",
        "AtCoder ARC AGC 2025 2026 editorial",
        "USACO Gold Platinum 2025 2026 solution",
        "ICPC regional 2025 2026 problem editorial",
        "SQLite PostgreSQL window functions recursive CTE",
        "POSIX PCRE regex backtracking parser",
        "Python asyncio concurrency lock deadlock",
        "dynamic programming bitmask interval SOS",
        "dynamic programming digit tree rerooting",
        "dynamic programming convex hull trick Li Chao",
        "graph shortest path Dijkstra Bellman-Ford Johnson",
        "network flow Dinic min-cost max-flow Hungarian",
        "bipartite matching Hopcroft-Karp Blossom",
        "segment tree lazy propagation beats merge sort tree",
        "Fenwick binary indexed tree treap splay tree",
        "heavy light decomposition link cut tree",
        "computational geometry convex hull half-plane Voronoi",
        "string algorithms KMP Z-function suffix array SAM",
        "string Manacher Aho-Corasick rolling hash",
        "number theory NTT FFT polynomial division",
        "number theory Pollard rho Miller Rabin Tonelli Shanks",
        "IEEE 754 floating point Kahan summation numerical stability",
        "recursive descent Pratt parser AST bytecode evaluator",
        "LRU LFU cache B-tree skip list lock-free ring buffer",
        "topological sort Tarjan SCC 2-SAT bridge articulation",
        "minimum spanning tree Kruskal Union-Find DSU rollback",
        "matrix exponentiation Berlekamp-Massey linear recurrence",
        "streaming algorithms Bloom filter HyperLogLog Count-Min",
        "Linux bash awk jq sed pipeline edge cases",
        "cryptographic HMAC AES-GCM constant-time verification",
        "PyTorch Triton CUDA reduction softmax numerical precision",
        "HTTP2 QUIC framing HPACK binary protocol parser",
        "UTF-8 Unicode normalization grapheme cluster parser",
        "cron schedule RRULE calendar timezone DST edge cases",
        "CSV JSON YAML TOML strict RFC parser edge cases",
        "Git packfile diff Myers patience algorithm Python",
        "compression LZ77 Huffman Burrows-Wheeler RLE Python",
        "SAT DPLL CDCL constraint propagation solver Python",
        "linear algebra LU QR Cholesky SVD conditioning Python",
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
        "amortized complexity worst case adversarial input",
        "tie-breaking lexicographical order deterministic output",
        "negative weights zero cycles disconnected components",
        "off-by-one inclusive exclusive boundary test cases",
        "modulo prime inverse factorial combination overflow",
        "floating point epsilon NaN infinity subnormal edge cases",
        "unicode surrogate pair multibyte offset edge cases",
        "memory limit cache locality vectorization benchmark",
        "idempotency retry timeout backpressure simulation",
        "differential testing brute force oracle Python",
        "directed acyclic graph longest path cycle detection",
        "Euler tour flattened subtree range update query",
        "Mo algorithm offline queries sqrt decomposition",
        "two pointers sliding window exact invariant proof",
        "bitmask subset convolution fast Walsh Hadamard",
        "planar graph duality Euler characteristic verification",
        "suffix automaton distinct substrings occurrence count",
        "interval tree sweep line rectangle union area",
        "game theory Grundy Sprague-Grundy nimber calculation",
        "probability expected value Markov linear system Python",
        "randomized hashing collision probability verification",
        "deterministic finite automaton minimization Hopcroft",
        "expression evaluator operator precedence associativity",
        "dependency resolver topological version constraint SAT",
        "rate limiter token bucket leaky bucket sliding log",
        "consistent hashing virtual nodes rebalance simulation",
        "Merkle tree inclusion proof verification Python",
        "Raft consensus log replication term safety test",
        "MVCC snapshot isolation write skew anomaly SQL",
        "B+ tree split merge underflow invariant test Python",
        "garbage collector mark sweep cycle reference count",
        "regex NFA Thompson construction subset DFA Python",
        "ELF Mach-O binary header struct unpack edge cases",
        "IPv4 IPv6 CIDR subnet prefix aggregation edge cases",
        "DNS wire format compression pointer loop validation",
        "JWT JWS signature validation algorithm confusion test",
        "TLS X.509 certificate chain expiry validation edge",
        "SQL query planner join ordering cost model exercise",
        "sparse matrix CSR CSC SpMV exact multiplication",
        "FFT convolution polynomial root finding precision",
        "automatic differentiation reverse mode tape Python",
        "K-means DBSCAN spectral clustering numerical stability",
        "Kalman filter recursive least squares matrix update",
        "simplex LP dual degeneracy cycling Bland rule Python",
        "A* Dijkstra heuristic admissibility tie breaking",
        "alpha-beta pruning minimax transposition table test",
        "event loop timer scheduling fairness cancellation",
        "actor mailbox backpressure bounded channel deadlock",
        "ring buffer SPSC MPMC wraparound boundary tests",
        "trie compressed radix Patricia prefix lookup Python",
        "bloom filter false positive rate optimal hash count",
        "CRDT G-Counter PN-Counter LWW-Element-Set merge test",
        "vector clock Lamport timestamp causal ordering test",
        "circuit breaker half-open state transition test",
        "WAL write-ahead log crash recovery checkpoint replay",
        "LSM tree compaction tombstone bloom filter lookup",
        "inverted index BM25 phrase proximity scoring Python",
        "spatial R-tree quadtree k-d tree nearest neighbor",
        "geohash H3 spherical Haversine distance edge cases",
        "SIMD bit-parallel Myers edit distance Levenshtein",
    )
    for dom, ang in itertools.product(code_domains, code_angles):
        _add("systems_code_2026", f"{dom} {ang}")

    # Stream 3: Real OpenAPI 3.1 / MCP / Cloud / DB / DevOps Tool Schemas (~2,400+ queries)
    tool_apis = (
        "OpenAPI 3.1 specification",
        "Model Context Protocol MCP 2026",
        "JSON-RPC 2.0 protocol",
        "Stripe REST API idempotency",
        "GitHub REST GraphQL API",
        "GitLab REST API pipelines",
        "Kubernetes API deployment autoscaling",
        "Cloudflare Workers KV R2 D1 API",
        "AWS S3 SQS DynamoDB IAM API",
        "AWS Lambda Step Functions EventBridge API",
        "Google Cloud BigQuery PubSub Storage API",
        "Azure CosmosDB KeyVault AKS API",
        "Slack Web Events Block Kit API",
        "Twilio messaging voice webhook API",
        "SendGrid Postmark email API",
        "Prometheus PromQL Alertmanager HTTP API",
        "Grafana Loki Tempo HTTP API",
        "Elasticsearch OpenSearch query DSL API",
        "GraphQL specification error extensions",
        "OAuth 2.1 PKCE OIDC token exchange",
        "gRPC status codes deadline retry policy",
        "PostgreSQL wire protocol transaction",
        "Redis RESP3 streams consumer group",
        "Kafka Admin Consumer Group offset API",
        "OpenTelemetry OTLP trace metrics logs schema",
        "Docker Engine OCI container registry API",
        "HuggingFace Hub Inference Endpoints REST API",
        "Modal Baseten Fly.io machine deployment API",
        "Linear Jira Asana issue workflow API",
        "Notion Confluence Google Drive Docs API",
        "Shopify WooCommerce inventory checkout API",
        "Plaid Alpaca Interactive Brokers trading API",
        "Datadog PagerDuty incident escalation API",
        "Terraform Vault Consul HCP REST API",
        "Supabase Neon PlanetScale branching API",
        "FastAPI Pydantic v2 strict JSON schema",
        "Anthropic OpenAI tool calling function schema",
        "LangGraph CrewAI MCP tool orchestration",
        "S3 Glacier lifecycle multipart upload API",
        "WebAuthn FIDO2 Passkey attestation API",
    )
    tool_specs = (
        "JSON schema parameters required fields examples",
        "HTTP 429 retry-after exponential backoff handling",
        "cursor pagination next_token response schema",
        "422 validation error field recovery workflow",
        "idempotency key conflict 409 retry specification",
        "multi-step tool call orchestration state transitions",
        "structured output schema strict validation rules",
        "batch endpoint partial failure error codes",
        "authentication scope permission 403 error schema",
        "rate limit quota headers remaining reset timestamp",
        "webhook signature HMAC verification payload schema",
        "streaming server-sent events chunk format",
        "filter sort query parameters syntax examples",
        "conditional update ETag optimistic concurrency 412",
        "resource lifecycle create patch delete schema",
        "401 token refresh rotation retry protocol",
        "404 not found fallback lookup resolution workflow",
        "503 service unavailable circuit breaker fallback",
        "async long-running operation polling status 202",
        "multipart file upload presigned URL workflow",
        "bulk upsert conflict resolution merge policy",
        "role-based access control policy evaluation schema",
        "dry-run validation preview diff response schema",
        "transaction rollback saga compensation workflow",
        "schema versioning deprecation header migration",
        "nested object array enum oneOf JSON schema",
        "nullable optional default parameter semantics",
        "timezone ISO-8601 date range query validation",
        "currency decimal precision minor units schema",
        "audit log event correlation trace_id schema",
        "dead letter queue redrive error payload schema",
        "search facet aggregation highlight response",
        "streaming tool call incremental argument delta",
        "health check readiness liveness probe schema",
        "quota exceeded billing limit 402 error handling",
        "CORS preflight custom header authorization spec",
        "compression gzip zstd content-encoding negotiation",
        "GraphQL cursor relay connection edges pageInfo",
        "gRPC bidirectional stream flow control metadata",
        "MCP resource prompt sampling capability schema",
        "MCP tool annotation readOnly destructive idempotent",
        "JSON Patch RFC 6902 Merge Patch RFC 7396",
        "RFC 9457 problem details HTTP error JSON",
        "SCIM 2.0 user group provisioning filter schema",
        "CloudEvents 1.0 structured binary event schema",
        "OpenAPI discriminator polymorphism webhook callback",
        "database migration lock timeout retry strategy",
        "container exec attach log stream exit code API",
        "secret rotation lease renewal TTL API workflow",
        "DNS record propagation TTL validation workflow",
        "TLS certificate ACME challenge validation API",
        "object storage presigned POST policy conditions",
        "queue visibility timeout heartbeat extend API",
        "distributed lock lease fencing token protocol",
        "feature flag targeting rollout evaluation API",
        "billing subscription proration invoice webhook",
        "refund dispute chargeback evidence submission API",
        "CI/CD workflow dispatch artifact download API",
        "pull request review check run annotation API",
        "metrics PromQL range query step alignment API",
    )
    for api, spec in itertools.product(tool_apis, tool_specs):
        _add("atem_tool_schemas", f"{api} {spec}")

    # Stream 4: Strictly Post-Cutoff 2026+ Multi-Doc DeepSearch & Citation Grounding (~3,200+ queries)
    ds_subjects = (
        "arXiv 2026 reinforcement learning verifiable rewards RLVR",
        "arXiv 2026 self-distillation SDPO on-policy reasoning",
        "arXiv 2026 multi-teacher on-policy distillation MOPD",
        "arXiv 2026 speculative decoding block diffusion DFlash",
        "arXiv 2026 vision language model grounding hallucination",
        "arXiv 2026 calibration ECE conformal prediction LLM",
        "arXiv 2026 long context sliding window NoPE sparse attention",
        "arXiv 2026 mixture of experts routing quantization FP8 FP4",
        "arXiv 2026 agentic tool use SWE coding benchmark",
        "arXiv 2026 mechanistic interpretability sparse autoencoder",
        "arXiv 2026 alignment reward hacking oversight verification",
        "arXiv 2026 Muon optimizer second-order training scaling",
        "arXiv 2026 test-time compute reasoning effort scaling",
        "arXiv 2026 formal theorem proving Lean 4 math",
        "arXiv 2026 protein folding drug discovery structure 2026",
        "arXiv 2026 quantum error correction logical qubit 2026",
        "arXiv 2026 battery solid-state electrolyte energy density 2026",
        "arXiv 2026 fusion tokamak stellarator plasma confinement 2026",
        "IETF RFC published 2026 protocol specification",
        "NIST 2026 post-quantum cryptography AI standard",
        "W3C WHATWG 2026 web platform specification update",
        "ISO IEC 2026 cybersecurity AI governance standard",
        "PyTorch 2026 release notes compiler attention benchmarks",
        "vLLM SGLang 2026 release notes serving throughput",
        "Triton CUTLASS FlashAttention 4 2026 kernel benchmarks",
        "NVIDIA Blackwell Rubin CUDA 2026 hardware benchmarks",
        "AMD MI350 MI400 ROCm 2026 inference benchmarks",
        "Nature 2026 quantitative physics materials climate findings",
        "Science 2026 quantitative biology energy chemistry findings",
        "Cell NEJM Lancet 2026 clinical trial quantitative outcomes",
        "Federal Reserve ECB IMF 2026 macroeconomic statistics report",
        "BIS World Bank OECD 2026 financial stability inflation report",
        "IEA IRENA IPCC 2026 global energy grid renewable capacity",
        "EIA 2026 electricity generation nuclear solar storage report",
        "NASA ESA JAXA 2026 space mission orbital telemetry findings",
        "CERN Fermilab LIGO 2026 particle gravitational wave results",
        "WHO CDC 2026 epidemiology vaccine efficacy quantitative",
        "Linux kernel 2026 release notes scheduler filesystem benchmarks",
        "Python 3.14 3.15 Rust Go 2026 release performance benchmarks",
        "PostgreSQL SQLite DuckDB 2026 release query benchmarks",
        "EU AI Act US semiconductor export policy 2026 figures",
        "TSMC Intel Samsung 2nm GAA 2026 foundry yield metrics",
        "HBM4 CXL NVLink UALink 2026 interconnect bandwidth specs",
        "global datacenter power grid GW capacity forecast 2026",
        "autonomous vehicle robotaxi Waymo safety miles 2026 report",
        "commercial aviation SAF efficiency emissions 2026 report",
        "semiconductor lithography High-NA EUV throughput 2026",
        "undersea fiber cable satellite Starlink throughput 2026",
        "open-weight LLM MiniMax DeepSeek Qwen Kimi GLM 2026 report",
        "Meta Muse Claude GPT Gemini 2026 benchmark evaluation",
    )
    ds_facets = (
        "quantitative metrics table results January February 2026",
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
        "memory footprint KV cache compression ratio 2026",
        "power efficiency joules per token watts TDP 2026",
        "yield defect density wafer cost projection 2026",
        "clinical trial hazard ratio primary endpoint percentage 2026",
        "quarterly GDP CPI unemployment basis points 2026",
        "battery cycle life Wh/kg charging C-rate 2026",
        "qubit gate fidelity coherence time threshold 2026",
        "solar cell perovskite efficiency stability hours 2026",
        "training compute GPU hours cluster MFU ETTR 2026",
        "benchmark leaderboard pass rate Elo rating 2026",
        "real-world deployment latency P99 SLA metrics 2026",
        "interconnect bandwidth TB/s latency nanoseconds 2026",
        "storage NVMe IOPS SSD offload latency 2026",
        "distillation student teacher convergence gap 2026",
        "synthetic data filter pass rate precision recall 2026",
        "multimodal vision resolution token compression ratio 2026",
        "tool call accuracy multi-turn completion rate 2026",
        "calibration Brier score ECE abstention coverage 2026",
        "quantization accuracy retention perplexity delta 2026",
        "kernel TFLOP/s arithmetic intensity roofline 2026",
        "inference batch size TTFT ITL throughput Pareto 2026",
        "long-context retrieval needle-in-haystack 128k 1M 2026",
        "code generation repository SWE pass@1 rate 2026",
        "safety red-team refusal false-positive rate 2026",
        "supply chain capital expenditure billions USD 2026",
        "grid interconnection queue battery storage GWh 2026",
        "carbon capture cost per ton direct air 2026",
        "orbital payload mass dollars per kg launch cadence 2026",
        "biotech clinical phase 3 response rate months 2026",
        "formal proof verification rate automated prover 2026",
        "cybersecurity CTF vulnerability remediation rate 2026",
        "financial agent valuation accuracy benchmark 2026",
        "robotics manipulation success rate control Hz 2026",
        "speech audio latency WER streaming benchmark 2026",
        "video generation temporal consistency FVD score 2026",
        "database OLAP OLTP query latency TPC-H 2026",
        "network congestion control BBR QUIC throughput 2026",
        "compiler LLVM GCC codegen speedup benchmark 2026",
        "operating system scheduling tail latency P99.9 2026",
        "cryptography ML-KEM ML-DSA key size cycle count 2026",
        "privacy differential epsilon utility tradeoff 2026",
        "federated learning communication rounds accuracy 2026",
        "causal inference treatment effect sensitivity bound 2026",
    )
    for subj, fac in itertools.product(ds_subjects, ds_facets):
        _add("deepsearch_post_cutoff", f"{subj} {fac}")

    # Stream 5: Non-STEM Finance, Quantitative Economics, Tax, Actuarial, Law & Formal Logic (~2,600+ queries)
    nonstem_fields = (
        "OpenStax Principles of Macroeconomics",
        "OpenStax Principles of Microeconomics",
        "OpenStax Principles of Finance",
        "OpenStax Financial Accounting",
        "OpenStax Managerial Accounting",
        "OpenStax Introductory Statistics",
        "CFA Level 1 quantitative methods time value money",
        "CFA Level 2 fixed income bond duration convexity",
        "CFA Level 2 derivatives Black-Scholes put-call parity",
        "CFA Level 3 portfolio management Sharpe Treynor CAPM",
        "CFA corporate issuers DCF WACC NPV IRR",
        "CFA financial statement analysis inventory LIFO FIFO",
        "CFA leases pensions deferred tax assets liabilities",
        "CFA currency FX forward parity triangular arbitrage",
        "CFA credit risk CVA hazard rate swap valuation",
        "FRM market risk VaR expected shortfall copula",
        "Actuarial Exam P probability Bayes distribution",
        "Actuarial Exam FM interest theory annuity amortization",
        "Actuarial Exam FAM life contingencies survival reserve",
        "CPA corporate individual tax deduction credit basis",
        "CPA partnership S-corp capital gains depreciation MACRS",
        "MIT OpenCourseWare game theory Nash equilibrium",
        "mechanism design auction theory VCG revenue equivalence",
        "Stanford Encyclopedia of Philosophy modal formal logic",
        "Stanford Encyclopedia of Philosophy decision theory paradox",
        "econometrics OLS instrumental variables 2SLS",
        "econometrics difference-in-differences panel fixed effects",
        "econometrics time series ARIMA GARCH cointegration",
        "corporate finance M&A accretion dilution LBO IRR",
        "operations research linear programming simplex duality",
        "operations research integer programming transportation",
        "queueing theory Little law M/M/1 M/M/c Erlang",
        "inventory management EOQ newsvendor safety stock",
        "antitrust economics SSNIP HHI Lerner index",
        "public finance tax incidence deadweight loss Ramsey",
        "international trade Ricardian Heckscher-Ohlin tariff",
        "monetary economics Taylor rule IS-LM Mundell-Fleming",
        "constitutional administrative statutory interpretation",
        "contract remedies expectation reliance restitution damages",
        "tort negligence comparative fault strict liability",
        "intellectual property patent copyright fair use",
        "cognitive psychology signal detection d-prime psychophysics",
        "epidemiology odds ratio relative risk sensitivity PPV",
        "demography life table fertility net reproduction rate",
        "formal semantics predicate logic natural deduction",
        "voting theory Arrow impossibility Condorcet Borda",
        "social choice Shapley value Banzhaf power index",
        "behavioral economics prospect theory hyperbolic discounting",
    )
    nonstem_angles = (
        "worked quantitative problem step by step numerical answer",
        "exact calculation exercise with verified answer",
        "mixed strategy payoff matrix equilibrium calculation",
        "elasticity consumer producer surplus deadweight loss",
        "GDP CPI deflator multiplier inflation quantitative",
        "yield to maturity Macaulay modified duration example",
        "arbitrage free pricing binomial tree worked problem",
        "expected utility risk aversion certainty equivalent",
        "propositional predicate logic truth table countermodel",
        "Bayesian updating posterior probability worked exercise",
        "shadow price dual constraint sensitivity numerical",
        "net present value internal rate of return calculation",
        "variance covariance portfolio weight Sharpe optimization",
        "hypothesis testing power p-value confidence interval",
        "marginal cost monopoly Cournot Bertrand Stackelberg",
        "comparative advantage opportunity cost trade exercise",
        "contract damages restitution statutory rule case",
        "tax incidence effective rate fiscal multiplier example",
        "inventory EOQ safety stock newsvendor model calculation",
        "causal graph backdoor adjustment Simpson paradox",
        "Black-Scholes delta gamma vega theta hedging problem",
        "interest rate swap fixed floating valuation calculation",
        "forward rate spot rate bootstrapping yield curve",
        "Dupont ROE ROA leverage ratio reconciliation exercise",
        "free cash flow FCFF FCFE terminal value valuation",
        "cash flow statement indirect method reconciliation",
        "depreciation straight line double declining tax shield",
        "break-even contribution margin operating leverage",
        "cost of equity CAPM DDM WACC calculation exercise",
        "annuity perpetuity growing cash flow exact present value",
        "survival probability force of mortality actuarial value",
        "Monte Carlo VaR historical parametric calculation",
        "credit spread default probability recovery rate",
        "LBO debt paydown exit multiple sponsor IRR calculation",
        "M&A exchange ratio EPS accretion dilution problem",
        "LIFO reserve inventory turnover gross margin adjustment",
        "deferred tax liability temporary difference calculation",
        "capital budgeting mutually exclusive projects EAA",
        "efficient frontier minimum variance two-asset portfolio",
        "Sharpe Sortino information ratio Jensen alpha Treynor",
        "bond immunization duration matching cash flow matching",
        "convertible bond conversion parity premium calculation",
        "real options abandonment expansion binomial valuation",
        "Gini coefficient Lorenz curve inequality calculation",
        "Solow growth steady state capital output ratio",
        "Phillips curve Okun law sacrifice ratio calculation",
        "central bank reserve requirement money multiplier",
        "purchasing power parity covered interest parity FX",
        "regression R-squared t-stat F-test omitted variable bias",
        "sensitivity specificity likelihood ratio Bayes clinical",
        "Markov transition matrix steady state absorbing chain",
        "decision tree expected monetary value EVPI EVSI",
        "PERT CPM critical path slack time variance calculation",
        "Shapley value cooperative game allocation exercise",
        "first-price second-price auction Bayes-Nash bid",
    )
    for fld, ang in itertools.product(nonstem_fields, nonstem_angles):
        _add("nonstem_analytical", f"{fld} {ang}")

    # Stream 6: Diverse Real-World 2026 Prose & Multilingual Topics for 25/25 IFEval (~1,200+ queries)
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
        "deep-sea hydrothermal vent mineral ecology",
        "glacial ice core paleoclimate isotope reconstruction",
        "urban heat island reflective pavement microclimate",
        "autonomous warehouse fleet pathfinding logistics",
        "optical satellite laser interlink communication",
        "biodegradable mycelium packaging manufacturing",
        "tidal barrage marine turbine corrosion engineering",
        "automated greenhouse hydroponic spectral lighting",
        "seismic base isolation elastomeric bridge bearings",
        "synthetic aperture radar deforestation monitoring",
        "industrial waste heat organic Rankine cycle",
        "direct air carbon capture sorbent regeneration",
        "microgrid islanding inverter grid-forming control",
        "pharmaceutical continuous flow reactor synthesis",
        "underwater acoustic sonar coral reef mapping",
        "heritage wooden architecture fire suppression",
        "high-altitude balloon stratospheric telecommunications",
        "railroad ballast track geometry ultrasonic inspection",
        "port container crane scheduling berth allocation",
        "municipal wastewater phosphorus recovery struvite",
        "rare earth magnet recycling hydrometallurgy",
        "smart grid demand response time-of-use pricing",
        "wildfire early detection infrared tower networks",
        "pedestrian crowd flow emergency evacuation modeling",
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
        "2026 comparative international benchmarks",
        "2026 retrofitting legacy infrastructure",
        "2026 workforce training operational safety",
        "2026 open standards interoperability specs",
        "2026 insurance risk underwriting metrics",
        "2026 extreme weather stress testing",
        "2026 circular economy end-of-life recycling",
        "2026 digital twin simulation validation",
        "2026 cybersecurity telemetry resilience",
        "2026 financing project economics IRR",
        "2026 urban planning zoning integration",
        "2026 acoustics vibration comfort limits",
        "2026 energy storage grid balancing",
        "2026 inspection automation robotics",
        "2026 multi-decade durability field data",
    )
    for dom, ang in itertools.product(if_domains, if_angles):
        _add("ifeval_topic_seeds", f"{dom} {ang}")

    # Stream 7: Post-Cutoff 2026+ Factual Calibration & Unanswerable Probes (~1,000+ queries)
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
        "2026 maritime shipping canal transit volume statistics",
        "2026 global aviation passenger load factor fuel stats",
        "2026 Olympic World Championship verified records",
        "2026 major volcano earthquake USGS telemetry records",
        "2026 deep space telescope JWST Rubin discovery catalog",
        "2026 sovereign bond yields inflation official releases",
        "2026 grid-scale battery storage commissioning records",
        "2026 submarine cable landing capacity Tbps specs",
        "2026 commercial fusion startup funding milestones",
        "2026 major open source runtime Python Rust Linux releases",
        "2026 global wheat rice copper lithium production stats",
        "2026 UNESCO World Heritage new inscriptions",
        "2026 high-speed rail line openings length speed",
        "2026 clinical Alzheimer oncology phase 3 approvals",
        "2026 Arctic Antarctic sea ice extent satellite data",
    )
    cal_angles = (
        "official press release exact dates numbers 2026",
        "verified statistics report January February 2026",
        "verified statistics report March April 2026",
        "verified statistics report May June 2026",
        "verified statistics report July August 2026",
        "verified statistics report September October 2026",
        "verified statistics report November December 2026",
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
        "official registry database verified entry 2026",
        "independent replication verified measurements 2026",
        "regulatory filing exact quantitative disclosure 2026",
        "statistical yearbook revision exact count 2026",
        "observatory catalog coordinates magnitude 2026",
        "customs trade balance volume metric tons 2026",
        "public utility commission approved tariff MW 2026",
        "national academy consensus report figures 2026",
        "technical consortium benchmark certification 2026",
        "multicenter trial cohort size p-value 2026",
        "geological survey depth magnitude coordinates 2026",
        "patent grant technical performance claim 2026",
        "standards committee ratified version specs 2026",
        "fleet telemetry annualized safety rate 2026",
        "satellite altimetry sea level anomaly mm 2026",
        "foundry wafer starts per month capacity 2026",
        "power grid peak demand reserve margin GW 2026",
        "datacenter PUE cooling water usage ratio 2026",
        "open benchmark leaderboard verified submission 2026",
    )
    for subj, ang in itertools.product(cal_subjects, cal_angles):
        _add("calibration_post_cutoff_2026", f"{subj} {ang}")

    # Stream 8: Circuit Engineering, EE, Control Theory, DSP, Thermo, Fluids & Materials (~2,000+ queries — M4 Table 1/2!)
    eng_sources = (
        "MIT OpenCourseWare 6.002 circuits electronics",
        "MIT OpenCourseWare 6.003 signals systems",
        "MIT OpenCourseWare 6.012 microelectronic devices MOSFET",
        "MIT OpenCourseWare 6.302 feedback control systems",
        "MIT OpenCourseWare 6.341 discrete-time signal processing",
        "MIT OpenCourseWare 2.001 mechanics materials stress strain",
        "MIT OpenCourseWare 2.005 thermal-fluids heat transfer",
        "MIT OpenCourseWare 2.006 fluid dynamics Navier-Stokes",
        "MIT OpenCourseWare 3.012 materials science thermodynamics",
        "MIT OpenCourseWare 16.01 aerospace propulsion aerodynamics",
        "Razavi CMOS analog integrated circuit design",
        "Sedra Smith microelectronic circuits worked",
        "Oppenheim Schafer signals systems DSP worked",
        "Ogata Franklin feedback control engineering",
        "Pozar microwave engineering transmission lines RF",
        "Incropera DeWitt heat mass transfer worked",
        "Cengel thermodynamics Rankine Brayton refrigeration",
        "Munson White fluid mechanics pipe flow boundary layer",
        "Hibbeler Beer Johnston statics dynamics beams",
        "Callister materials science diffusion phase diagram",
        "AllAboutCircuits AC DC op-amp filter calculation",
        "LibreTexts Electrical Engineering circuits signals",
        "LibreTexts Mechanical Engineering thermodynamics fluids",
        "LibreTexts Chemical Engineering reactor separation",
        "FE PE Electrical Mechanical Civil Engineering worked",
        "Berkeley EE105 EE120 EE140 analog DSP problem set",
        "Stanford EE102A EE114 EE214 analog IC problem set",
        "Caltech EE44 EE114 circuits electronics problem set",
        "CMOS digital VLSI delay power sizing logical effort",
        "RF antenna link budget Friis noise figure SNR",
        "power electronics buck boost converter inductor ripple",
        "digital communications QAM BER Shannon capacity",
        "information theory Huffman entropy channel capacity",
        "robotics forward inverse kinematics Jacobian dynamics",
        "structural engineering truss bending moment buckling",
        "chemical reactor CSTR PFR residence time conversion",
        "distillation McCabe-Thiele mass transfer tray stages",
        "semiconductor physics p-n junction depletion carrier",
        "acoustics impedance waveguide Helmholtz resonator",
        "orbital astrodynamics Hohmann transfer delta-v",
    )
    eng_topics = (
        "worked quantitative problem exact numerical answer",
        "op-amp gain bandwidth slew rate stability calculation",
        "MOSFET small-signal transconductance gm output resistance",
        "BJT bias point common emitter voltage gain exercise",
        "differential amplifier CMRR tail current calculation",
        "current mirror cascode impedance swing worked problem",
        "Bode plot phase margin gain margin Nyquist stability",
        "root locus PID controller steady-state error calculation",
        "state-space controllability observability pole placement",
        "Laplace transform transfer function step response",
        "Z-transform FIR IIR digital filter frequency response",
        "DFT FFT spectral leakage Nyquist sampling theorem",
        "transmission line impedance matching Smith chart VSWR",
        "waveguide cutoff frequency attenuation dispersion",
        "buck boost converter duty cycle ripple efficiency",
        "logical effort Elmore delay CMOS sizing calculation",
        "static timing setup hold slack clock skew exercise",
        "Shannon channel capacity SNR Eb/N0 link budget",
        "conduction convection radiation thermal resistance NTU",
        "heat exchanger LMTD effectiveness fin efficiency",
        "Rankine Brayton Otto Diesel cycle thermal efficiency",
        "vapor compression refrigeration COP enthalpy problem",
        "Darcy-Weisbach Moody friction head loss pipe flow",
        "compressible flow Mach shock nozzle isentropic ratio",
        "lift drag Reynolds boundary layer airfoil calculation",
        "beam shear bending moment deflection Euler buckling",
        "Mohr circle principal stress von Mises yield criterion",
        "torsion circular shaft polar moment angle of twist",
        "Fick diffusion Arrhenius creep fatigue Paris law",
        "binary phase diagram lever rule eutectic composition",
        "CSTR PFR reaction kinetics conversion Damkohler",
        "p-n junction built-in potential depletion width capacitance",
        "bandgap Fermi level carrier concentration mobility",
        "thermal noise Johnson Nyquist shot noise SNR figure",
        "PLL phase-locked loop loop bandwidth jitter calculation",
        "ADC DAC ENOB SQNR quantization noise INL DNL",
        "switched capacitor integrator charge sharing error",
        "Hohmann bi-elliptic orbital transfer delta-v period",
        "rocket Tsiolkovsky specific impulse staging mass ratio",
        "kinematics DH parameters manipulator Jacobian torque",
        "Kalman filter LQR optimal gain Riccati calculation",
        "Fourier series power spectral density Parseval exercise",
        "three-phase balanced delta wye power factor correction",
        "transformer equivalent circuit efficiency voltage reg",
        "induction synchronous motor slip torque speed problem",
        "photovoltaic solar cell fill factor efficiency MPP",
        "acoustic waveguide decibel transmission loss SPL",
        "finite element stiffness matrix nodal displacement",
        "vibration damped natural frequency resonance Q-factor",
        "psychrometrics humid air wet-bulb enthalpy mixing",
    )
    for src, top in itertools.product(eng_sources, eng_topics):
        _add("engineering_circuits_2026", f"{src} {top}")

    return queries


_QUANT_DENSITY_RE = re.compile(
    r"(?:\\frac|\\int|\\sum|\\sqrt|equation|theorem|proof|worked\s+example|problem\s+\d+|exercise\s+\d+|"
    r"solution\s*:|answer\s*:|assert\s+|def\s+[a-z_]|SELECT\s+|```python|\b\d+(?:\.\d+)?\s*(?:m/s|kg|mol|Hz|kHz|MHz|GHz|Ω|ohm|V|mV|A|mA|W|MW|GW|J|kJ|eV|Pa|atm|K|°C|%)\b)",
    flags=re.IGNORECASE,
)


def score_doc_rlvr_density(doc: dict[str, Any]) -> float:
    """Zero-cost deterministic CPU scorer ranking harvested docs by verifiable RLVR problem density."""
    md = str(doc.get("markdown") or "")
    if len(md) < 300:
        return 0.0
    sample = md[:12000]
    hits = len(_QUANT_DENSITY_RE.findall(sample))
    n_nums = len(re.findall(r"\b\d+(?:\.\d+)?\b", sample))
    code_bonus = 2.5 if ("```python" in sample or "def " in sample or "assert " in sample) else 0.0
    math_bonus = 2.0 if ("$" in sample or "\\boxed" in sample or "Solution" in sample or "Answer" in sample) else 0.0
    fresh_bonus = 1.5 if doc.get("post_cutoff_verified") else 0.0
    len_norm = min(1.0, len(sample) / 2000.0)
    return round((hits * 1.2 + min(n_nums, 40) * 0.15 + code_bonus + math_bonus + fresh_bonus) * len_norm, 3)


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
    max_workers: int = 24,
    streams_filter: set[str] | None = None,
    exclude_urls_jsonl: Path | None = None,
    shared_tavily_cache: Path | None = None,
    seed: int = 2026,
) -> dict[str, Any]:
    """Execute massive concurrent Local-PC Tavily full-markdown harvesting + Firecrawl PDF fallback + 24-split audit."""
    import random  # noqa: PLC0415

    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    tavily_cache = shared_tavily_cache if shared_tavily_cache is not None else (output_dir / "tavily_md_cache")
    tavily_cache.mkdir(parents=True, exist_ok=True)
    fc_cache = output_dir / "firecrawl_pdf_cache"
    fc_cache.mkdir(parents=True, exist_ok=True)

    query_bank = build_massive_tavily_query_bank()
    if streams_filter:
        query_bank = [(s, q) for s, q in query_bank if s in streams_filter]
    # Interleave across ALL 8 streams cleanly so any credit budget covers every vertical proportionally!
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
    if exclude_urls_jsonl is not None and exclude_urls_jsonl.exists():
        with exclude_urls_jsonl.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if ln.strip():
                    try:
                        u = str(json.loads(ln).get("url") or "").strip()
                        if u:
                            seen_urls.add(u)
                    except Exception:
                        pass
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

    # Skip already-cached queries cleanly if resuming or select exact budget-sized uncached slice!
    uncached_queries: list[tuple[str, str]] = []
    cached_queries: list[tuple[str, str]] = []
    for pair in interleaved:
        _s, q = pair
        qh = hashlib.sha256(f"{q}|{max_results_per_query}|md".encode()).hexdigest()[:24]
        if (tavily_cache / f"{qh}.json").exists():
            cached_queries.append(pair)
        else:
            uncached_queries.append(pair)
    active_queries = cached_queries + uncached_queries[: max(0, max_tavily_credits // 2)]

    def _atomic_write_text(path: Path, text: str) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)

    def _flush_checkpoint() -> None:
        _atomic_write_text(
            docs_path,
            "\n".join(json.dumps(r, ensure_ascii=False) for r in raw_docs) + ("\n" if raw_docs else ""),
        )
        _atomic_write_text(
            items_path,
            "\n".join(json.dumps(r, ensure_ascii=False) for r in extracted_items) + ("\n" if extracted_items else ""),
        )
        _atomic_write_text(
            ds_docs_path,
            "\n".join(json.dumps(r, ensure_ascii=False) for r in deepsearch_docs) + ("\n" if deepsearch_docs else ""),
        )
        _atomic_write_text(topics_path, "\n".join(dict.fromkeys(clean_topics)) + ("\n" if clean_topics else ""))
        _atomic_write_text(
            output_dir / "pdf_fallback_queue.jsonl",
            "\n".join(
                json.dumps({"stream": s, "url": u, "title": t[:200], "published_date": pd}, ensure_ascii=False)
                for s, u, t, pd in pdf_fallback_urls
            )
            + ("\n" if pdf_fallback_urls else ""),
        )

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, 24))) as pool:
        futs = [pool.submit(_run_query, pair) for pair in active_queries]
        done_q = 0
        for fut in as_completed(futs):
            done_q += 1
            stream, _query, results = fut.result()
            if done_q % 250 == 0:
                print(
                    f"[massive-tavily] {done_q}/{len(active_queries)} queries | "
                    f"tavily={ledger.tavily_used}/{ledger.max_tavily_credits} | "
                    f"docs={len(raw_docs)} items={len(extracted_items)} ds={len(deepsearch_docs)} "
                    f"topics={len(clean_topics)} pdf_q={len(pdf_fallback_urls)} ({round(time.time() - t0, 1)}s)",
                    flush=True,
                )
            if done_q % 1000 == 0:
                _flush_checkpoint()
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
                        and stream
                        in (
                            "stem_olympiad_2026",
                            "deepsearch_post_cutoff",
                            "nonstem_analytical",
                            "engineering_circuits_2026",
                            "systems_code_2026",
                        )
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

    # Persist sorted high-value PDF/JS fallback queue so an async Firecrawl worker can run concurrently without blocking!
    pdf_fallback_urls.sort(key=lambda e: (0 if ".pdf" in e[1].lower() or "arxiv" in e[1].lower() else 1, e[0], e[1]))
    pdf_queue_path = output_dir / "pdf_fallback_queue.jsonl"
    pdf_queue_path.write_text(
        "\n".join(
            json.dumps({"stream": s, "url": u, "title": t[:200], "published_date": pd}, ensure_ascii=False)
            for s, u, t, pd in pdf_fallback_urls
        )
        + ("\n" if pdf_fallback_urls else ""),
        encoding="utf-8",
    )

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

        fc_batch = pdf_fallback_urls[: max_firecrawl_credits + 200]
        print(
            f"[massive-firecrawl] Starting precision PDF/JS fallback on {len(fc_batch)} URLs "
            f"(cap={max_firecrawl_credits} credits)...",
            flush=True,
        )
        fc_done = 0
        with ThreadPoolExecutor(max_workers=10) as fc_pool:
            for rec in fc_pool.map(_fc_one, fc_batch):
                fc_done += 1
                if fc_done % 100 == 0:
                    print(
                        f"[massive-firecrawl] {fc_done}/{len(fc_batch)} | "
                        f"fc={ledger.firecrawl_used}/{ledger.max_firecrawl_credits} | docs={len(raw_docs)} "
                        f"({round(time.time() - t0, 1)}s)",
                        flush=True,
                    )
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

    # Persist deduplicated outputs atomically cleanly to disk
    _atomic_write_text(
        docs_path, "\n".join(json.dumps(r, ensure_ascii=False) for r in raw_docs) + ("\n" if raw_docs else "")
    )
    _atomic_write_text(
        items_path,
        "\n".join(json.dumps(r, ensure_ascii=False) for r in extracted_items) + ("\n" if extracted_items else ""),
    )
    _atomic_write_text(
        ds_docs_path,
        "\n".join(json.dumps(r, ensure_ascii=False) for r in deepsearch_docs) + ("\n" if deepsearch_docs else ""),
    )
    uniq_topics = list(dict.fromkeys(clean_topics))
    _atomic_write_text(topics_path, "\n".join(uniq_topics) + ("\n" if uniq_topics else ""))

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
    p.add_argument("--max_workers", type=int, default=24)
    p.add_argument("--streams", default=None, help="Optional comma-separated subset of streams.")
    p.add_argument(
        "--exclude_urls_jsonl", default=None, help="Optional prior raw_docs JSONL to skip already-seen URLs."
    )
    p.add_argument("--shared_tavily_cache", default=None, help="Optional shared Tavily query cache directory.")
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
        exclude_urls_jsonl=Path(args.exclude_urls_jsonl) if args.exclude_urls_jsonl else None,
        shared_tavily_cache=Path(args.shared_tavily_cache) if args.shared_tavily_cache else None,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
