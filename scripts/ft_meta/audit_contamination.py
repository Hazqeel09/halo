#!/usr/bin/env python
"""Three-layer contamination auditor (exact SHA-256, 13-word span, and 5-gram containment) checking training JSONL
datasets against all 9 sealed evaluation splits, with optional scrubbing."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None

SEALED_SPLITS: tuple[tuple[str, str | None, str, str], ...] = (
    ("HuggingFaceH4/MATH-500", None, "test", "problem"),
    ("HuggingFaceH4/aime_2024", None, "train", "problem"),
    ("math-ai/aime25", None, "test", "problem"),
    ("openai/openai_humaneval", None, "test", "prompt"),
    ("fingertap/GPQA-Diamond", None, "test", "question"),
    ("TIGER-Lab/MMLU-Pro", None, "validation", "question"),
    ("TIGER-Lab/MMLU-Pro", None, "test", "question"),
    ("google/IFEval", None, "train", "prompt"),
    ("google-research-datasets/mbpp", "sanitized", "test", "prompt"),
)

_INSTRUCTION_PREFIXES = (
    "solve the following problem step by step. put only your final answer inside \\boxed{}.",
    "solve the following math problem step by step. put your final answer inside \\boxed{}.",
    "write a clean, self-contained python solution for the following task. put your final python code inside a single ```python ... ``` code block.",
    "write a clean, self-contained python solution for the following task. put your complete python code inside a single ```python ... ``` code block.",
    "complete the following python function cleanly and accurately. return the complete function implementation inside a single ```python ... ``` code block.",
)


def normalize_for_audit(text: str) -> str:
    """Strip common instruction wrappers, LaTeX formatting noise, and collapse whitespace."""
    low = re.sub(r"\s+", " ", (text or "").strip().lower())
    for pref in _INSTRUCTION_PREFIXES:
        if low.startswith(pref):
            low = low[len(pref) :].strip()
    low = re.sub(r"\\(?:left|right|text|mathrm|mathbf|textbf|dfrac|tfrac)\b", " ", low)
    return re.sub(r"\s+", " ", low).strip()


def words_of(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalize_for_audit(text))


def sha256_norm(text: str) -> str:
    return hashlib.sha256(normalize_for_audit(text).encode("utf-8")).hexdigest()


def ngrams(tokens: list[str], n: int) -> frozenset[str]:
    if len(tokens) < n:
        return frozenset()
    return frozenset(" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def extract_row_text(row: dict[str, Any]) -> str:
    """Extract the prompt text from either a raw crawled JSONL record or an offline GRPO group row."""
    if isinstance(row.get("problem"), str):
        return row["problem"]
    prompt = row.get("prompt")
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        return "\n".join(str(m.get("content") or "") for m in prompt if isinstance(m, dict))
    return str(row.get("question") or "")


class ContaminationAuditor:
    """Multi-layer index implementing exact hash, GPT-4/Llama-3 13-word span, and 5-gram containment checks."""

    def __init__(self, sealed_texts: list[tuple[str, str]]) -> None:
        self.sealed_meta: list[tuple[str, str]] = []
        self.exact_hashes: dict[str, int] = {}
        self.span13_index: dict[str, int] = {}
        self.gram5_index: dict[str, set[int]] = {}
        self.gram5_sizes: list[int] = []

        for split_name, raw_text in sealed_texts:
            norm = normalize_for_audit(raw_text)
            if not norm:
                continue
            idx = len(self.sealed_meta)
            self.sealed_meta.append((split_name, norm[:180]))
            self.exact_hashes[hashlib.sha256(norm.encode("utf-8")).hexdigest()] = idx
            toks = re.findall(r"[a-z0-9]+", norm)
            for sp13 in ngrams(toks, 13):
                self.span13_index.setdefault(sp13, idx)
            g5 = ngrams(toks, 5)
            self.gram5_sizes.append(len(g5))
            for g in g5:
                self.gram5_index.setdefault(g, set()).add(idx)

    @classmethod
    def from_sealed_benchmarks(cls) -> ContaminationAuditor:
        if load_dataset is None:
            raise RuntimeError("datasets package is required to load sealed HF benchmarks.")
        items: list[tuple[str, str]] = []
        for ds_id, cfg, split, col in SEALED_SPLITS:
            label = f"{ds_id}:{split}"
            for row in load_dataset(ds_id, cfg, split=split):
                txt = str(row.get(col) or "")
                if txt:
                    items.append((label, txt))
        return cls(items)

    def check_text(self, text: str, *, gram5_threshold: float = 0.35) -> dict[str, Any]:
        norm = normalize_for_audit(text)
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        exact_hit = self.exact_hashes.get(h)
        toks = re.findall(r"[a-z0-9]+", norm)
        span13_hit = None
        for sp13 in ngrams(toks, 13):
            if sp13 in self.span13_index:
                span13_hit = self.span13_index[sp13]
                break

        g5 = ngrams(toks, 5)
        best_g5 = 0.0
        best_g5_idx = None
        if len(g5) >= 2:
            counts: dict[int, int] = {}
            for g in g5:
                for idx in self.gram5_index.get(g, ()):
                    counts[idx] = counts.get(idx, 0) + 1
            for idx, shared in counts.items():
                denom = min(len(g5), self.gram5_sizes[idx])
                if denom <= 0:
                    continue
                # Require >= 4 shared 5-grams on normal prompts to avoid boilerplate noise, while requiring 100%
                # containment (shared == denom) on short 6-7 word prompts (denom in {2, 3}) so paraphrases can't hide.
                min_shared = 4 if denom >= 4 else denom
                if shared < min_shared:
                    continue
                score = shared / float(denom)
                if score > best_g5:
                    best_g5 = score
                    best_g5_idx = idx

        contaminated = (exact_hit is not None) or (span13_hit is not None) or (best_g5 >= gram5_threshold)
        matched_idx = exact_hit if exact_hit is not None else (span13_hit if span13_hit is not None else best_g5_idx)
        return {
            "contaminated": contaminated,
            "exact_match": exact_hit is not None,
            "span13_match": span13_hit is not None,
            "max_gram5_containment": round(best_g5, 4),
            "matched_split": self.sealed_meta[matched_idx][0] if matched_idx is not None else None,
            "matched_preview": self.sealed_meta[matched_idx][1] if matched_idx is not None else None,
        }

    def audit_jsonl(
        self,
        input_jsonl: Path,
        *,
        gram5_threshold: float = 0.35,
        scrub_output: Path | None = None,
    ) -> dict[str, Any]:
        rows = [json.loads(ln) for ln in input_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        exact_cnt = 0
        span13_cnt = 0
        gram5_cnt = 0
        flagged: list[dict[str, Any]] = []
        closest: list[tuple[float, int, str, str | None]] = []
        clean_rows: list[dict[str, Any]] = []

        for idx, row in enumerate(rows):
            txt = extract_row_text(row)
            res = self.check_text(txt, gram5_threshold=gram5_threshold)
            if res["exact_match"]:
                exact_cnt += 1
            if res["span13_match"]:
                span13_cnt += 1
            if res["max_gram5_containment"] >= gram5_threshold:
                gram5_cnt += 1
            closest.append((res["max_gram5_containment"], idx, normalize_for_audit(txt)[:140], res["matched_split"]))
            if res["contaminated"]:
                flagged.append({"row_index": idx, "train_preview": normalize_for_audit(txt)[:140], **res})
            else:
                clean_rows.append(row)

        if scrub_output is not None:
            scrub_output.parent.mkdir(parents=True, exist_ok=True)
            with scrub_output.open("w", encoding="utf-8") as f:
                for r in clean_rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

        closest.sort(key=lambda t: t[0], reverse=True)
        return {
            "input_jsonl": str(input_jsonl),
            "sealed_eval_items_indexed": len(self.sealed_meta),
            "train_rows_audited": len(rows),
            "clean_rows": len(clean_rows),
            "contaminated_rows": len(flagged),
            "exact_matches": exact_cnt,
            "span13_matches": span13_cnt,
            "gram5_near_duplicates": gram5_cnt,
            "gram5_threshold": gram5_threshold,
            "max_observed_gram5_overlap": closest[0][0] if closest else 0.0,
            "top_5_closest_pairs": [
                {"gram5_overlap": s, "row_index": i, "train_preview": p, "closest_sealed_split": m}
                for s, i, p, m in closest[:5]
            ],
            "flagged_samples": flagged[:10],
            "scrubbed_output_jsonl": str(scrub_output) if scrub_output is not None else None,
        }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Three-layer contamination auditor against all 9 sealed eval splits.")
    p.add_argument("--input_jsonl", required=True)
    p.add_argument("--output_report", default=None)
    p.add_argument("--scrub_output", default=None)
    p.add_argument("--gram5_threshold", type=float, default=0.35)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    auditor = ContaminationAuditor.from_sealed_benchmarks()
    report = auditor.audit_jsonl(
        Path(args.input_jsonl),
        gram5_threshold=args.gram5_threshold,
        scrub_output=Path(args.scrub_output) if args.scrub_output else None,
    )
    if args.output_report:
        Path(args.output_report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
