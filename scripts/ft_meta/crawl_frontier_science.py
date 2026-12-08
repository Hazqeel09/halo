#!/usr/bin/env python
"""Production multi-source frontier STEM & algorithmic problem harvester using Tavily Search + Firecrawl Scrape
(via runtime env vars TAVILY_API_KEY and FIRECRAWL_API_KEY) with disk caching, license/URL provenance, and
deterministic parsers for FYKOS Physics Brawl PDFs, full Rosalind catalogs, and verified Project Euler problems."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Queries strictly avoid sealed evaluation benchmarks (MATH-500, AIME 2024/2025, HumanEval, GPQA, MMLU-Pro, IFEval).
DEFAULT_QUERIES: tuple[tuple[str, str], ...] = (
    ("physics_brawl", "Physics Brawl Online FYKOS 2025 OR 2024 solutions pdf"),
    ("physics_brawl", "Physics Brawl Online FYKOS 2023 OR 2022 OR 2021 solutions pdf"),
    ("physics_brawl", "Physics Brawl Online FYKOS 2020 OR 2019 OR 2018 solutions pdf"),
    ("physics_brawl", "Physics Brawl Online FYKOS 2017 OR 2016 OR 2015 OR 2014 solutions pdf"),
    ("bio_comp", "site:rosalind.info/problems/ DNA RNA protein probability algorithm"),
)

FYKOS_PDF_SEEDS: tuple[tuple[str, str], ...] = (
    ("physics_brawl_2025", "https://cdn.static.fykos.cz/physics-brawl-online-2025/solutions.pdf"),
    ("physics_brawl_2024", "https://online.fyziklani.cz/download/2024/solutions.pdf"),
    ("physics_brawl_2023", "https://physicsbrawl.org/download/2023/solutions.pdf"),
    ("physics_brawl_2022", "https://physicsbrawl.org/download/2022/solutions.pdf"),
    ("physics_brawl_2021", "https://online.fyziklani.cz/download/2021/solutions.pdf"),
    ("physics_brawl_2020", "https://online.fyziklani.cz/download/2020/solutions.pdf"),
    ("physics_brawl_2019", "https://fyziklani.org/download/2019/solutions.pdf"),
    ("physics_brawl_2018", "https://online.fyziklani.cz/download/2018/solutions.pdf"),
    ("physics_brawl_2017", "https://online.fyziklani.cz/download/2017/solutions.pdf"),
    ("physics_brawl_2016", "https://online.fyziklani.cz/download/2016/solutions.pdf"),
    ("physics_brawl_2015", "https://online.fyziklani.cz/download/2015/solutions.pdf"),
    ("physics_brawl_2014", "https://online.fyziklani.cz/download/2014/solutions.pdf"),
    ("physics_brawl_2013", "https://online.fyziklani.cz/download/2013/solutions.pdf"),
    ("physics_brawl_2012", "https://online.fyziklani.cz/download/2012/solutions.pdf"),
)

ROSALIND_TRACKS: tuple[tuple[str, str], ...] = (
    ("bioinformatics-stronghold", "bio_rosalind_stronghold"),
    ("algorithmic-heights", "algo_rosalind_heights"),
    ("python-village", "code_rosalind_python"),
    ("bioinformatics-textbook-track", "bio_rosalind_textbook"),
)

PROJECT_EULER_ANSWERS_URL = "https://raw.githubusercontent.com/lucky-bai/projecteuler-solutions/master/Solutions.md"
_PE_DISALLOWED_MARKERS = (
    ".txt",
    ".png",
    ".gif",
    ".svg",
    "<img",
    "download",
    "shown below",
    "diagram",
    "in the figure",
    "file containing",
    "text file",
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
    timeout: float = 60.0,
    max_retries: int = 5,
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
                time.sleep(6.0 * (attempt + 1))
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


def firecrawl_scrape(
    url: str,
    *,
    api_key: str,
    only_main: bool = True,
    cache_dir: Path | None = None,
    delay_sec: float = 0.0,
) -> dict[str, Any]:
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cp = cache_dir / f"{hashlib.sha256(url.encode('utf-8')).hexdigest()[:24]}.json"
        if cp.exists():
            cached = json.loads(cp.read_text(encoding="utf-8"))
            if cached.get("markdown"):
                return {"markdown": cached["markdown"], "_cached": True}
    if delay_sec > 0.0:
        time.sleep(delay_sec)
    body = {"url": url, "formats": ["markdown"], "onlyMainContent": only_main}
    res = _http_post_json(
        "https://api.firecrawl.dev/v1/scrape",
        body,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=75.0,
    )
    data = dict(res.get("data") or res)
    if cache_dir is not None and data.get("markdown"):
        cp = cache_dir / f"{hashlib.sha256(url.encode('utf-8')).hexdigest()[:24]}.json"
        cp.write_text(
            json.dumps({"url": url, "markdown": str(data["markdown"])}, ensure_ascii=False), encoding="utf-8"
        )
    return data


def _strip_code_fence(block: str) -> str:
    m = _CODE_BLOCK_RE.search(block)
    raw = m.group(1) if m else block
    lines = [ln[4:] if ln.startswith("    ") else ln for ln in raw.strip().splitlines()]
    return "\n".join(ln.rstrip() for ln in lines).strip()


def strip_project_euler_html(raw: str) -> str | None:
    """Clean Project Euler minimal HTML (preserving native MathJax LaTeX) and reject external-file/diagram tasks."""
    if not raw or len(raw) < 40 or any(m in raw.lower() for m in _PE_DISALLOWED_MARKERS):
        return None
    s = re.sub(r"<br\s*/?>", "\n", raw, flags=re.IGNORECASE)
    s = re.sub(r"</p\s*>", "\n\n", s, flags=re.IGNORECASE)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    cleaned = re.sub(r"\n{3,}", "\n\n", s).strip()
    return cleaned if 55 <= len(cleaned) <= 2200 else None


def extract_fykos_problems(markdown: str, *, domain: str, source_url: str) -> list[dict[str, Any]]:
    """Parse Firecrawl PDF-to-Markdown output of official FYKOS Physics Brawl Online solutions."""
    items: list[dict[str, Any]] = []
    if not markdown or len(markdown) < 250:
        return items
    sections = re.split(r"(?:^|\n)#{1,3}\s*(?:Problem|Task)\s+[A-Z0-9.]+[^\n]*\n", markdown, flags=re.IGNORECASE)
    for sec in sections[1:]:
        sec = sec.strip()
        if len(sec) < 220 or len(sec) > 14000:
            continue
        sec = re.sub(r"^\s*\d+\s+points?\s*\n+", "", sec, flags=re.IGNORECASE)
        paras = [p.strip() for p in re.split(r"\n\s*\n", sec) if p.strip()]
        stmt_parts: list[str] = []
        sol_start = 0
        for idx, p in enumerate(paras):
            if (p.startswith("_") or p.startswith("*")) and len(stmt_parts) < 5:
                cleaned = re.sub(r"[_*]", "", p).strip()
                if (
                    len(cleaned) > 55
                    or "?" in cleaned
                    or any(w in cleaned.lower() for w in ("find", "calculate", "determine", "what is"))
                ):
                    stmt_parts.append(cleaned)
                sol_start = idx + 1
            elif stmt_parts:
                sol_start = idx
                break
        if not stmt_parts or sol_start >= len(paras):
            continue
        prob = " ".join(stmt_parts).strip()
        sol = "\n\n".join(paras[sol_start:]).strip()
        if (
            len(prob) < 80
            or len(prob) > 2200
            or any(bad in prob.lower() for bad in ("look up", "see figure", "in the picture", "shown below"))
        ):
            continue
        m_eq = re.findall(
            r"(?:=|\\approx|\\doteq|is|equals)\s*\$?([-+]?\d+(?:\.\d+)?)\s*(?:\\cdot\s*10\^\{?([-+]?\d+)\}?)?",
            sol[-700:],
        )
        if not m_eq:
            continue
        num, exp = m_eq[-1]
        ans = f"{num}e{exp}" if exp else num
        if not re.search(r"\d", ans) or len(ans) > 24:
            continue
        items.append(
            {
                "domain": domain,
                "verifier": "math_symbolic",
                "source_url": source_url,
                "source_license": "FYKOS-open-archive",
                "problem": prob,
                "answer": ans,
                "solution": sol[:2000],
            }
        )
    return items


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
                        "source_license": "Rosalind-open-edu",
                        "problem": (
                            f"{statement}\n\nGiven the following input dataset:\n```\n{sample_in}\n```\n"
                            "Compute the exact output step by step and put ONLY the exact final output inside \\boxed{}."
                        ),
                        "answer": sample_out,
                        "solution": "",
                    }
                )
            return items

    if "fykos" in source_url.lower() or "fyziklani" in source_url.lower() or "physicsbrawl" in source_url.lower():
        fykos_parsed = extract_fykos_problems(markdown, domain=domain, source_url=source_url)
        if fykos_parsed:
            return fykos_parsed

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
        if not ans_clean or len(ans_clean) > 40 or not re.search(r"[\d\\frac\+\-\^]", ans_clean):
            continue
        sol_split = re.split(r"(?:^|\n)(?:#{1,4}\s*)?Solution\b[:\s]*", chunk, maxsplit=1, flags=re.IGNORECASE)
        prob_text = sol_split[0].strip()
        sol_text = sol_split[1].strip() if len(sol_split) > 1 else ""
        if len(prob_text) < 60 or len(prob_text) > 2500 or f"\\boxed{{{ans_clean}}}" in prob_text:
            continue
        items.append(
            {
                "domain": domain,
                "verifier": "math_symbolic",
                "source_url": source_url,
                "source_license": "open-public-contest",
                "problem": prob_text,
                "answer": ans_clean,
                "solution": sol_text[:2500],
            }
        )
    return items


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Production multi-source frontier STEM & algorithm crawler via Tavily + Firecrawl."
    )
    p.add_argument("--output_jsonl", default="data/frontier_science_crawled.jsonl")
    p.add_argument("--telemetry_json", default="data/frontier_crawl_telemetry.json")
    p.add_argument("--cache_dir", default="data/firecrawl_cache")
    p.add_argument("--target_items", type=int, default=1480)
    p.add_argument("--scrape_delay_sec", type=float, default=3.2)
    p.add_argument("--include_project_euler", action="store_true", default=True)
    p.add_argument("--blocked_hashes_json", default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    tavily_key = os.environ.get("TAVILY_API_KEY", "").strip()
    firecrawl_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    if not tavily_key or not firecrawl_key:
        raise RuntimeError("Both TAVILY_API_KEY and FIRECRAWL_API_KEY environment variables must be set.")

    t0 = time.time()
    cache_dir = Path(args.cache_dir)
    seen_hashes: set[str] = set()
    if args.blocked_hashes_json and Path(args.blocked_hashes_json).exists():
        for txt in json.loads(Path(args.blocked_hashes_json).read_text(encoding="utf-8")):
            seen_hashes.add(text_sha256(str(txt)))

    records: list[dict[str, Any]] = []
    by_domain: dict[str, int] = {}
    tavily_calls = 0
    firecrawl_calls = 0
    cache_hits = 0

    def _add(item: dict[str, Any]) -> bool:
        h = text_sha256(str(item.get("problem") or ""))
        if h in seen_hashes:
            return False
        seen_hashes.add(h)
        item["problem_sha256"] = h
        item.setdefault("crawled_via", ["tavily", "firecrawl"])
        records.append(item)
        dom = str(item.get("domain", "unknown"))
        by_domain[dom] = by_domain.get(dom, 0) + 1
        return True

    def _scrape(url: str, *, only_main: bool = True) -> str:
        nonlocal firecrawl_calls, cache_hits
        try:
            res = firecrawl_scrape(
                url,
                api_key=firecrawl_key,
                only_main=only_main,
                cache_dir=cache_dir,
                delay_sec=args.scrape_delay_sec,
            )
            if res.get("_cached"):
                cache_hits += 1
            else:
                firecrawl_calls += 1
            return str(res.get("markdown") or "")
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            print(f"[crawl] Firecrawl warning ({url}): {e}", flush=True)
            return ""

    # 1. Discover & scrape FYKOS Physics Brawl Online official solutions PDFs (2012-2025)
    fykos_targets: list[tuple[str, str]] = list(FYKOS_PDF_SEEDS)
    seen_pdf_urls = {u for _, u in fykos_targets}
    for domain, query in DEFAULT_QUERIES:
        try:
            for r in tavily_search(query, api_key=tavily_key, max_results=5):
                u = str(r.get("url") or "").strip()
                if (
                    u.endswith(".pdf")
                    and u not in seen_pdf_urls
                    and any(k in u.lower() for k in ("fykos", "fyziklani", "physicsbrawl"))
                ):
                    seen_pdf_urls.add(u)
                    fykos_targets.append((domain, u))
            tavily_calls += 1
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            print(f"[crawl] Tavily warning ({domain}): {e}", flush=True)

    for dom, url in fykos_targets:
        md = _scrape(url, only_main=False)
        for item in extract_fykos_problems(md, domain=dom, source_url=url):
            _add(item)

    # 2. Discover & scrape full 4-track Rosalind Bioinformatics & Algorithmic Heights catalog
    ros_slugs: list[tuple[str, str]] = []
    seen_slugs: set[str] = set()
    for loc, dom in ROSALIND_TRACKS:
        md = _scrape(f"https://rosalind.info/problems/list-view/?location={loc}")
        for sl in sorted(set(re.findall(r"/problems/([a-z0-9_]+)/", md))):
            if sl in ("list-view", "locations", "tree-view", "topics") or sl in seen_slugs:
                continue
            seen_slugs.add(sl)
            ros_slugs.append((dom, f"https://rosalind.info/problems/{sl}/"))

    for dom, url in ros_slugs:
        if len(records) >= args.target_items:
            break
        md = _scrape(url)
        for item in extract_verifiable_items(md, domain=dom, source_url=url):
            _add(item)

    # 3. Verified Project Euler self-contained MathJax LaTeX problems until target_items
    if args.include_project_euler and len(records) < args.target_items:
        ans_md = _scrape(PROJECT_EULER_ANSWERS_URL, only_main=False)
        pe_answers = {
            int(m.group(1)): m.group(2).strip()
            for m in re.finditer(r"(?m)^\s*(\d{1,3})\.\s*([-+]?\d+(?:\.\d+)?)\s*$", ans_md)
        }
        if pe_answers.get(1) == "233168" and pe_answers.get(2) == "4613732":
            for pid in sorted(pe_answers):
                if len(records) >= args.target_items:
                    break
                raw_md = _scrape(f"https://projecteuler.net/minimal={pid}", only_main=False)
                clean_prob = strip_project_euler_html(raw_md)
                if clean_prob:
                    _add(
                        {
                            "domain": "math_algo_euler",
                            "verifier": "math_symbolic",
                            "source_url": f"https://projecteuler.net/problem={pid}",
                            "source_license": "ProjectEuler-CC-BY-NC-SA-4.0",
                            "euler_id": pid,
                            "problem": clean_prob,
                            "answer": pe_answers[pid],
                            "solution": "",
                        }
                    )

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    telemetry = {
        "elapsed_sec": round(time.time() - t0, 1),
        "tavily_search_calls": tavily_calls,
        "firecrawl_scrape_calls": firecrawl_calls,
        "firecrawl_cache_hits": cache_hits,
        "verifiable_items_extracted": len(records),
        "items_by_domain": dict(sorted(by_domain.items(), key=lambda kv: -kv[1])),
    }
    tel_path = Path(args.telemetry_json)
    tel_path.parent.mkdir(parents=True, exist_ok=True)
    tel_path.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    print(json.dumps(telemetry, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
