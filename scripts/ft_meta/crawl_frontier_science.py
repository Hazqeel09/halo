#!/usr/bin/env python
"""Frontier STEM & math problem harvester using Tavily Search + Firecrawl Scrape (strictly via runtime env vars
TAVILY_API_KEY and FIRECRAWL_API_KEY) with deterministic problem/answer extraction and zero-leakage deduplication."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Queries strictly avoid sealed evaluation benchmarks (MATH-500, AIME 2024, AIME 2025, HumanEval, GPQA, MMLU-Pro).
DEFAULT_QUERIES: tuple[tuple[str, str], ...] = (
    ("physics", "Physics Brawl Online FYKOS 2025 solutions pdf numerical answer"),
    ("physics", "Physics Brawl Online FYKOS 2024 solutions pdf numerical answer"),
    ("math_olympiad", "site:artofproblemsolving.com 2025 HMMT February problems solutions"),
    ("math_olympiad", "site:artofproblemsolving.com 2025 Putnam problems solutions"),
    ("math_conjecture", "site:erdosproblems.com solved 2025 OR 2026 theorem bound"),
    ("bio_comp", "site:rosalind.info/problems/ DNA RNA protein probability algorithm"),
)

# High-yield verified computational biology & quantitative genetics Rosalind problems (exact input -> output).
ROSALIND_SEEDS: tuple[str, ...] = (
    "https://rosalind.info/problems/dna/",
    "https://rosalind.info/problems/rna/",
    "https://rosalind.info/problems/revc/",
    "https://rosalind.info/problems/fib/",
    "https://rosalind.info/problems/gc/",
    "https://rosalind.info/problems/hamm/",
    "https://rosalind.info/problems/iprb/",
    "https://rosalind.info/problems/prot/",
    "https://rosalind.info/problems/subs/",
    "https://rosalind.info/problems/fibd/",
    "https://rosalind.info/problems/iev/",
    "https://rosalind.info/problems/lia/",
    "https://rosalind.info/problems/mrna/",
    "https://rosalind.info/problems/perm/",
    "https://rosalind.info/problems/prtm/",
    "https://rosalind.info/problems/splc/",
    "https://rosalind.info/problems/pper/",
    "https://rosalind.info/problems/prob/",
    "https://rosalind.info/problems/tran/",
    "https://rosalind.info/problems/tree/",
    "https://rosalind.info/problems/inod/",
    "https://rosalind.info/problems/sset/",
    "https://rosalind.info/problems/aspc/",
    "https://rosalind.info/problems/edit/",
    "https://rosalind.info/problems/eval/",
)

_PROBLEM_SPLIT_RE = re.compile(
    r"(?:^|\n)(?:#{1,4}\s*)?(?:Problem|Question|Exercise)\s*(?:\d+[a-z]?|[A-Z]\d+)[:.)\s]+",
    flags=re.IGNORECASE,
)
_ANSWER_RE = re.compile(
    r"(?:\\boxed\{([^{}]+)\}|(?:Final\s+)?Answer\s*[:=]\s*\$?([^\n$]{1,48})\$?)",
    flags=re.IGNORECASE,
)
_ROSALIND_PROB_RE = re.compile(r"#{1,4}\s*Problem\b(.*?)#{1,4}\s*Sample Dataset\b", flags=re.DOTALL | re.IGNORECASE)
_ROSALIND_IN_RE = re.compile(
    r"#{1,4}\s*Sample Dataset\b\s*(.*?)\s*#{1,4}\s*Sample Output\b", flags=re.DOTALL | re.IGNORECASE
)
_ROSALIND_OUT_RE = re.compile(
    r"#{1,4}\s*Sample Output\b\s*(.*?)(?:\n#{1,4}\s|\n\*\*|\nNote\b|\nHint\b|\nExtra Information|\nCitation|$)",
    flags=re.DOTALL | re.IGNORECASE,
)
_CODE_BLOCK_RE = re.compile(r"```[^\n]*\n(.*?)```", flags=re.DOTALL)


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def text_sha256(text: str) -> str:
    return hashlib.sha256(norm_text(text).encode("utf-8")).hexdigest()


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout: float = 45.0,
    max_retries: int = 4,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                time.sleep(2.5 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"POST {url} exhausted retries")


def tavily_search(query: str, *, api_key: str, max_results: int = 5) -> list[dict[str, Any]]:
    body = {
        "api_key": api_key,
        "query": query,
        "search_depth": "advanced",
        "max_results": max_results,
        "include_raw_content": False,
    }
    res = _http_post_json("https://api.tavily.com/search", body, headers={})
    return list(res.get("results") or [])


def firecrawl_scrape(url: str, *, api_key: str) -> dict[str, Any]:
    body = {"url": url, "formats": ["markdown"], "onlyMainContent": True}
    res = _http_post_json(
        "https://api.firecrawl.dev/v1/scrape",
        body,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=60.0,
    )
    return dict(res.get("data") or res)


def _strip_code_fence(block: str) -> str:
    m = _CODE_BLOCK_RE.search(block)
    raw = m.group(1) if m else block
    # Strip leading 4-space markdown indentation cleanly while preserving multi-line datasets.
    lines = [ln[4:] if ln.startswith("    ") else ln for ln in raw.strip().splitlines()]
    return "\n".join(ln.rstrip() for ln in lines).strip()


def extract_verifiable_items(markdown: str, *, domain: str, source_url: str) -> list[dict[str, Any]]:
    """Parse structured markdown from Firecrawl into verifiable ``(problem, answer, solution)`` records."""
    items: list[dict[str, Any]] = []
    if not markdown or len(markdown) < 120:
        return items

    if "rosalind.info/problems/" in source_url:
        m_in = _ROSALIND_IN_RE.search(markdown)
        m_out = _ROSALIND_OUT_RE.search(markdown)
        if m_in and m_out:
            m_prob = _ROSALIND_PROB_RE.search(markdown)
            statement = (m_prob.group(1) if m_prob else markdown[: m_in.start()]).strip()
            sample_in = _strip_code_fence(m_in.group(1))
            sample_out = _strip_code_fence(m_out.group(1))
            # Keep single-line / compact exact outputs so deterministic grading is unambiguous.
            if (
                80 <= len(statement) <= 3500
                and 1 <= len(sample_out) <= 240
                and "\n" not in sample_out
                and 1 <= len(sample_in) <= 1500
            ):
                items.append(
                    {
                        "domain": domain,
                        "verifier": "exact_output",
                        "source_url": source_url,
                        "problem": (
                            f"{statement}\n\nGiven the following input dataset:\n```\n{sample_in}\n```\n"
                            "Compute the exact output step by step and put ONLY the exact final output inside \\boxed{}."
                        ),
                        "answer": sample_out,
                        "solution": "",
                    }
                )
            return items

    chunks = _PROBLEM_SPLIT_RE.split(markdown)
    if len(chunks) <= 1:
        chunks = [markdown]
    for chunk in chunks:
        chunk = chunk.strip()
        if len(chunk) < 100 or len(chunk) > 7000:
            continue
        ans_matches = list(_ANSWER_RE.finditer(chunk))
        if not ans_matches:
            continue
        ans_raw = (ans_matches[-1].group(1) or ans_matches[-1].group(2) or "").strip()
        ans_clean = ans_raw.strip(" .,*`$")
        if not ans_clean or len(ans_clean) > 40:
            continue
        if not re.search(r"[\d\\frac\+\-\^]", ans_clean):
            continue
        sol_split = re.split(r"(?:^|\n)(?:#{1,4}\s*)?Solution\b[:\s]*", chunk, maxsplit=1, flags=re.IGNORECASE)
        prob_text = sol_split[0].strip()
        sol_text = sol_split[1].strip() if len(sol_split) > 1 else ""
        if len(prob_text) < 60 or len(prob_text) > 2500:
            continue
        if f"\\boxed{{{ans_clean}}}" in prob_text:
            continue
        items.append(
            {
                "domain": domain,
                "verifier": "math_symbolic",
                "source_url": source_url,
                "problem": prob_text,
                "answer": ans_clean,
                "solution": sol_text[:2500],
            }
        )
    return items


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Crawl verifiable frontier math/physics/bio problems via Tavily+Firecrawl."
    )
    p.add_argument("--output_jsonl", default="data/frontier_science_crawled.jsonl")
    p.add_argument("--telemetry_json", default="data/frontier_crawl_telemetry.json")
    p.add_argument("--max_results_per_query", type=int, default=3)
    p.add_argument("--max_scrapes", type=int, default=35)
    p.add_argument("--scrape_delay_sec", type=float, default=1.2)
    p.add_argument(
        "--blocked_hashes_json", default=None, help="Optional JSON list of blocked normalized problem texts."
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    tavily_key = os.environ.get("TAVILY_API_KEY", "").strip()
    firecrawl_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    if not tavily_key or not firecrawl_key:
        raise RuntimeError("Both TAVILY_API_KEY and FIRECRAWL_API_KEY environment variables must be set.")

    t0 = time.time()
    blocked_hashes: set[str] = set()
    if args.blocked_hashes_json and Path(args.blocked_hashes_json).exists():
        for txt in json.loads(Path(args.blocked_hashes_json).read_text(encoding="utf-8")):
            blocked_hashes.add(text_sha256(str(txt)))

    discovered: list[tuple[str, str]] = [("bio_comp", u) for u in ROSALIND_SEEDS]
    seen_urls: set[str] = {u for _, u in discovered}
    tavily_calls = 0
    for domain, query in DEFAULT_QUERIES:
        try:
            results = tavily_search(query, api_key=tavily_key, max_results=args.max_results_per_query)
            tavily_calls += 1
            for r in results:
                url = str(r.get("url") or "").strip()
                if not url or url in seen_urls:
                    continue
                if "aime" in url.lower():
                    continue
                seen_urls.add(url)
                discovered.append((domain, url))
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            print(f"[crawl] Tavily warning ({domain}): {e}", flush=True)

    scraped_ok = 0
    firecrawl_calls = 0
    seen_hashes = set(blocked_hashes)
    records: list[dict[str, Any]] = []
    by_domain: dict[str, int] = {}

    for idx, (domain, url) in enumerate(discovered[: args.max_scrapes]):
        if idx > 0 and args.scrape_delay_sec > 0:
            time.sleep(args.scrape_delay_sec)
        try:
            data = firecrawl_scrape(url, api_key=firecrawl_key)
            firecrawl_calls += 1
            md = str(data.get("markdown") or "")
            if md:
                scraped_ok += 1
            for item in extract_verifiable_items(md, domain=domain, source_url=url):
                h = text_sha256(item["problem"])
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                item["problem_sha256"] = h
                item["crawled_via"] = ["tavily", "firecrawl"]
                records.append(item)
                by_domain[domain] = by_domain.get(domain, 0) + 1
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            print(f"[crawl] Firecrawl warning ({url}): {e}", flush=True)

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    telemetry = {
        "elapsed_sec": round(time.time() - t0, 1),
        "tavily_search_calls": tavily_calls,
        "firecrawl_scrape_calls": firecrawl_calls,
        "urls_discovered": len(discovered),
        "pages_scraped_ok": scraped_ok,
        "verifiable_items_extracted": len(records),
        "items_by_domain": by_domain,
    }
    tel_path = Path(args.telemetry_json)
    tel_path.parent.mkdir(parents=True, exist_ok=True)
    tel_path.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    print(json.dumps(telemetry, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
