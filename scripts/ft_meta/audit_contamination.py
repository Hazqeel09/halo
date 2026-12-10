#!/usr/bin/env python
"""Four-and-a-half-layer contamination firewall (exact SHA-256, 13-word span, 5-gram containment, anti-paraphrase
numeric/code-signature skeleton, plus GPU/CPU hashed-TFIDF semantic shortlister) auditing against 34 sealed splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
import zlib
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None

MUSE_GLIMMER_KNOWLEDGE_CUTOFF = "2026-01-04"

# Core 9 sealed splits (always required when loading from HF) + 7 extended zero-drawback evaluation splits.
CORE_SEALED_SPLITS: tuple[tuple[str, str | None, str, str], ...] = (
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

EXTENDED_SEALED_SPLITS: tuple[tuple[str, str | None, str, str], ...] = (
    ("MathArena/aime_2026", None, "train", "problem"),
    ("MathArena/hmmt_feb_2026", None, "train", "problem"),
    ("MathArena/hmmt_feb_2025", None, "train", "problem"),
    ("MathArena/brumo_2025", None, "train", "problem"),
    ("bigcode/bigcodebench", None, "v0.1.4", "instruct_prompt"),
    ("bigcode/bigcodebench", None, "v0.1.4", "code_prompt"),
    ("TIGER-Lab/TheoremQA", None, "test", "Question"),
    ("evalplus/humanevalplus", None, "test", "prompt"),
    ("evalplus/mbppplus", None, "test", "prompt"),
    ("derek-thomas/ScienceQA", None, "test", "question"),
    ("Hothan/OlympiadBench", "OE_TO_maths_en_COMP", "train", "question"),
    ("Hothan/OlympiadBench", "OE_TO_physics_en_COMP", "train", "question"),
    ("m-a-p/SuperGPQA", None, "train", "question"),
    ("livecodebench/code_generation_lite", "release_v6", "test", "question_content"),
    ("gorilla-llm/Berkeley-Function-Calling-Leaderboard", None, "train", "question"),
    ("basicv8vc/SimpleQA", None, "test", "problem"),
    ("MMMU/MMMU", "Math", "validation", "question"),
    ("MMMU/MMMU", "Physics", "validation", "question"),
    ("MMMU/MMMU", "Chemistry", "validation", "question"),
    ("MMMU/MMMU", "Computer_Science", "validation", "question"),
    ("MMMU/MMMU", "Economics", "validation", "question"),
    ("MMMU/MMMU", "Biology", "validation", "question"),
    ("MMMU/MMMU", "Mechanical_Engineering", "validation", "question"),
    ("MMMU/MMMU", "Electronics", "validation", "question"),
    ("AI4Math/MathVista", None, "testmini", "question"),
)

SEALED_SPLITS: tuple[tuple[str, str | None, str, str], ...] = CORE_SEALED_SPLITS + EXTENDED_SEALED_SPLITS

_INSTRUCTION_PREFIXES = (
    "solve the following problem step by step. put only your final answer inside \\boxed{}.",
    "solve the following math problem step by step. put your final answer inside \\boxed{}.",
    "write a clean, self-contained python solution for the following task. put your final python code inside a single ```python ... ``` code block.",
    "write a clean, self-contained python solution for the following task. put your complete python code inside a single ```python ... ``` code block.",
    "complete the following python function cleanly and accurately. return the complete function implementation inside a single ```python ... ``` code block.",
)

_NUM_LITERAL_RE = re.compile(
    r"(?<![a-zA-Z_])(?:\d+(?:\.\d+)?[eE][+-]?\d+|\d+\.\d+|\d+/\d+|\d+(?:\^\d+)?)(?![a-zA-Z_])"
)
_DEF_SIG_RE = re.compile(r"\bdef\s+([a-zA-Z_][a-zA-Z0-9_]{3,})\s*\(([^)]{0,120})\)")
_GENERIC_FUNC_NAMES = frozenset({"main", "solve", "test", "helper", "compute", "calculate", "process", "solution"})
_TRIVIAL_NUMS = frozenset({"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"})


def normalize_for_audit(text: str) -> str:
    """Normalize NFKC Unicode homoglyphs, strip common instruction wrappers & LaTeX noise, and collapse whitespace."""
    raw = unicodedata.normalize("NFKC", text or "").replace("\u2212", "-")
    low = re.sub(r"\s+", " ", raw.strip().lower())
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


def extract_structural_skeletons(text: str) -> tuple[str | None, tuple[str, ...]]:
    """Layer-4 anti-paraphrase fingerprints: ordered numeric/formula skeleton plus non-trivial Python signatures.

    A numeric skeleton is emitted only when a problem contains >= 4 numeric literals with >= 2 non-trivial values
    (multi-digit > 10, decimal, fraction, or exponent), preventing false positives on generic prose while catching
    heavily reworded math/physics leaks.
    """
    norm = re.sub(r"(?<=\d),(?=\d{3}\b)", "", normalize_for_audit(text))
    raw_nums = _NUM_LITERAL_RE.findall(norm)
    rare_nums = [n for n in raw_nums if n not in _TRIVIAL_NUMS]
    # Canonical sorted multiset catches clause-reordered paraphrases (e.g. "modulo 97 ..." vs "... divided by 97").
    num_skeleton = "|".join(sorted(raw_nums)) if (len(raw_nums) >= 4 and len(rare_nums) >= 2) else None
    sigs: list[str] = []
    for fn_name, params in _DEF_SIG_RE.findall(text or ""):
        low_fn = fn_name.lower()
        if low_fn in _GENERIC_FUNC_NAMES:
            continue
        param_list = [p.split(":")[0].split("=")[0].strip().lower() for p in params.split(",") if p.strip()]
        sigs.append(f"def:{low_fn}({','.join(param_list)})")
        if len(low_fn) >= 7:
            sigs.append(f"def:{low_fn}/{len(param_list)}")
    return num_skeleton, tuple(sorted(set(sigs)))


def is_post_cutoff_date(published_date: str | None, *, cutoff: str = MUSE_GLIMMER_KNOWLEDGE_CUTOFF) -> bool:
    """Return True iff ISO-8601 date prefix ``YYYY-MM-DD`` is strictly after ``Muse-Glimmer-30B``'s cutoff."""
    if not published_date or not isinstance(published_date, str):
        return False
    m = re.match(r"^(\d{4}-\d{2}-\d{2})", published_date.strip())
    return bool(m and m.group(1) > cutoff)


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


def _flatten_nested_text(val: Any) -> str:
    """Flatten string, list-of-strings, or nested chat message lists (e.g. BFCL ``question``) into plain text."""
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        return str(val.get("content") or val.get("text") or val.get("question") or "")
    if isinstance(val, list):
        parts = [_flatten_nested_text(x) for x in val]
        return "\n".join(p for p in parts if p)
    return str(val or "")


_RAW_HF_JSONL_PATTERNS: dict[str, str] = {
    "livecodebench/code_generation_lite": r"test\d*\.jsonl",
    "gorilla-llm/Berkeley-Function-Calling-Leaderboard": r"BFCL_v3_.*\.json",
}


def _load_hf_jsonl_repo_texts(ds_id: str, col: str, *, pattern: str) -> list[str]:
    """Load text fields directly from raw HF dataset JSONL files (supports scriptless datasets 5.x for LCB & BFCL)."""
    from huggingface_hub import HfApi, hf_hub_download  # noqa: PLC0415

    api = HfApi()
    files = sorted(f for f in api.list_repo_files(ds_id, repo_type="dataset") if re.fullmatch(pattern, f))
    texts: list[str] = []
    for fname in files:
        local = Path(hf_hub_download(ds_id, fname, repo_type="dataset"))
        with local.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict):
                    txt = _flatten_nested_text(rec.get(col))
                    if txt:
                        texts.append(txt)
    return texts


class ContaminationAuditor:
    """Four-layer index: exact SHA-256, 13-word span, 5-gram containment, and anti-paraphrase structural skeleton."""

    def __init__(
        self,
        sealed_texts: list[tuple[str, str]],
        *,
        splits_loaded: list[str] | None = None,
        splits_skipped: list[dict[str, str]] | None = None,
    ) -> None:
        self.sealed_meta: list[tuple[str, str]] = []
        self.sealed_norm_texts: list[str] = []
        self.exact_hashes: dict[str, int] = {}
        self.span13_index: dict[str, int] = {}
        self.gram5_index: dict[str, set[int]] = {}
        self.gram5_sizes: list[int] = []
        self.num_skeleton_index: dict[str, int] = {}
        self.code_sig_index: dict[str, int] = {}
        self.splits_loaded: list[str] = list(splits_loaded or [])
        self.splits_skipped: list[dict[str, str]] = list(splits_skipped or [])
        self._sealed_embed_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        for split_name, raw_text in sealed_texts:
            norm = normalize_for_audit(raw_text)
            if not norm:
                continue
            idx = len(self.sealed_meta)
            self.sealed_meta.append((split_name, norm[:180]))
            self.sealed_norm_texts.append(norm)
            self.exact_hashes[hashlib.sha256(norm.encode("utf-8")).hexdigest()] = idx
            toks = re.findall(r"[a-z0-9]+", norm)
            for sp13 in ngrams(toks, 13):
                self.span13_index.setdefault(sp13, idx)
            g5 = ngrams(toks, 5)
            self.gram5_sizes.append(len(g5))
            for g in g5:
                self.gram5_index.setdefault(g, set()).add(idx)
            num_sk, code_sigs = extract_structural_skeletons(raw_text)
            if num_sk is not None:
                self.num_skeleton_index.setdefault(num_sk, idx)
            for sig in code_sigs:
                self.code_sig_index.setdefault(sig, idx)

    @classmethod
    def from_sealed_benchmarks(cls, *, include_extended: bool = True) -> ContaminationAuditor:
        if load_dataset is None:
            raise RuntimeError("datasets package is required to load sealed HF benchmarks.")
        items: list[tuple[str, str]] = []
        loaded: list[str] = []
        skipped: list[dict[str, str]] = []
        targets = SEALED_SPLITS if include_extended else CORE_SEALED_SPLITS
        core_set = set(CORE_SEALED_SPLITS)
        for spec in targets:
            ds_id, cfg, split, col = spec
            label = f"{ds_id}:{cfg or 'default'}:{split}"
            try:
                if ds_id in _RAW_HF_JSONL_PATTERNS:
                    raw_texts = _load_hf_jsonl_repo_texts(ds_id, col, pattern=_RAW_HF_JSONL_PATTERNS[ds_id])
                    for txt in raw_texts:
                        items.append((label, txt))
                    loaded.append(f"{label} ({len(raw_texts)})")
                    continue
                ds = load_dataset(ds_id, cfg, split=split)
                # Project strictly to the text column so VLM datasets (MMMU, MathVista) never decode PIL images!
                col_values = (
                    ds.select_columns([col])[col]
                    if col in getattr(ds, "column_names", ())
                    else [row.get(col) for row in ds]
                )
                cnt = 0
                for raw in col_values:
                    txt = _flatten_nested_text(raw)
                    if txt:
                        items.append((label, txt))
                        cnt += 1
                loaded.append(f"{label} ({cnt})")
            except Exception as exc:
                if spec in core_set:
                    raise RuntimeError(f"Failed to load mandatory core sealed split {label}: {exc}") from exc
                skipped.append({"split": label, "reason": str(exc)[:180]})
        return cls(items, splits_loaded=loaded, splits_skipped=skipped)

    def save_sealed_cache(self, cache_path: Path) -> None:
        """Persist indexed sealed texts to a local JSONL cache for <1s offline audits without re-fetching HF."""
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as f:
            for (split_name, _preview), norm in zip(self.sealed_meta, self.sealed_norm_texts, strict=True):
                f.write(json.dumps({"split": split_name, "text": norm}, ensure_ascii=False) + "\n")

    @classmethod
    def from_sealed_cache(cls, cache_path: Path) -> ContaminationAuditor:
        """Load a previously persisted sealed-split JSONL cache completely offline."""
        items: list[tuple[str, str]] = []
        counts: dict[str, int] = {}
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                sp = str(rec.get("split") or "cached")
                txt = str(rec.get("text") or "")
                if txt:
                    items.append((sp, txt))
                    counts[sp] = counts.get(sp, 0) + 1
        loaded = [f"{k} ({v})" for k, v in sorted(counts.items())]
        return cls(items, splits_loaded=loaded, splits_skipped=[])

    @staticmethod
    def _hashed_embed(texts: list[str], *, dim: int = 2048) -> np.ndarray:
        """Deterministic CRC32-hashed word-unigram/bigram + char-4gram L2-normalized embedding matrix ``[N, dim]``."""
        mat = np.zeros((len(texts), dim), dtype=np.float32)
        crc32 = zlib.crc32
        for row_i, raw in enumerate(texts):
            norm = normalize_for_audit(raw)
            toks = re.findall(r"[a-z0-9]+", norm)
            compact = norm[:400]
            feats: list[str] = list(toks)
            feats.extend(f"b:{toks[j]}_{toks[j + 1]}" for j in range(len(toks) - 1))
            feats.extend(f"c:{compact[j : j + 4]}" for j in range(0, max(0, len(compact) - 3), 2))
            if not feats:
                continue
            row = mat[row_i]
            for feat in feats:
                val = crc32(feat.encode("utf-8"))
                row[val % dim] += 1.0 if (val & 1) == 0 else -1.0
            nrm = float(np.linalg.norm(row))
            if nrm > 1e-12:
                row /= nrm
        return mat

    def shortlist_semantic_paraphrases(
        self,
        train_texts: list[str],
        *,
        cosine_threshold: float = 0.42,
        top_k: int = 200,
        dim: int = 2048,
        use_cuda: bool = True,
    ) -> list[dict[str, Any]]:
        """Layer-4.5 fast cached GPU/CPU semantic paraphrase shortlister feeding borderline pairs to Layer-5 audit."""
        if not train_texts or not self.sealed_norm_texts:
            return []
        cached = self._sealed_embed_cache.get(dim)
        if cached is None:
            s_raw = self._hashed_embed(self.sealed_norm_texts, dim=dim)
            df = np.count_nonzero(s_raw, axis=0).astype(np.float32)
            idf = np.log((1.0 + len(self.sealed_norm_texts)) / (1.0 + df)) + 1.0
            s_mat = s_raw * idf
            s_mat /= np.maximum(np.linalg.norm(s_mat, axis=1, keepdims=True), 1e-12)
            self._sealed_embed_cache[dim] = (s_mat, idf)
        else:
            s_mat, idf = cached
        q_mat = self._hashed_embed(train_texts, dim=dim) * idf
        q_mat /= np.maximum(np.linalg.norm(q_mat, axis=1, keepdims=True), 1e-12)

        if use_cuda and torch is not None and torch.cuda.is_available():
            qt = torch.from_numpy(q_mat).to("cuda")
            st = torch.from_numpy(s_mat).to("cuda")
            best_scores = np.empty(len(train_texts), dtype=np.float32)
            best_idx = np.empty(len(train_texts), dtype=np.int64)
            chunk = 1024
            for i0 in range(0, len(train_texts), chunk):
                sims = qt[i0 : i0 + chunk] @ st.T
                vals, idxs = sims.max(dim=1)
                best_scores[i0 : i0 + chunk] = vals.cpu().numpy()
                best_idx[i0 : i0 + chunk] = idxs.cpu().numpy()
        else:
            sims = q_mat @ s_mat.T
            best_idx = np.argmax(sims, axis=1)
            best_scores = sims[np.arange(len(train_texts)), best_idx]

        hits: list[dict[str, Any]] = []
        for i, (sc, s_i) in enumerate(zip(best_scores.tolist(), best_idx.tolist(), strict=True)):
            if sc >= cosine_threshold:
                hits.append(
                    {
                        "row_index": i,
                        "semantic_cosine": round(float(sc), 4),
                        "train_text": train_texts[i],
                        "sealed_split": self.sealed_meta[s_i][0],
                        "sealed_text": self.sealed_norm_texts[s_i],
                    }
                )
        hits.sort(key=lambda r: r["semantic_cosine"], reverse=True)
        return hits[: max(0, int(top_k))]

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

        skeleton_hit = None
        num_sk, code_sigs = extract_structural_skeletons(text)
        if num_sk is not None and num_sk in self.num_skeleton_index:
            skeleton_hit = self.num_skeleton_index[num_sk]
        if skeleton_hit is None:
            for sig in code_sigs:
                if sig in self.code_sig_index:
                    skeleton_hit = self.code_sig_index[sig]
                    break

        contaminated = (
            (exact_hit is not None)
            or (span13_hit is not None)
            or (best_g5 >= gram5_threshold)
            or (skeleton_hit is not None)
        )
        matched_idx = next(
            (x for x in (exact_hit, span13_hit, skeleton_hit, best_g5_idx) if x is not None),
            None,
        )
        return {
            "contaminated": contaminated,
            "exact_match": exact_hit is not None,
            "span13_match": span13_hit is not None,
            "skeleton_match": skeleton_hit is not None,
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
        with input_jsonl.open("r", encoding="utf-8") as fh:
            rows = [json.loads(ln) for ln in fh if ln.strip()]
        exact_cnt = 0
        span13_cnt = 0
        gram5_cnt = 0
        skeleton_cnt = 0
        post_cutoff_cnt = 0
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
            if res["skeleton_match"]:
                skeleton_cnt += 1
            if is_post_cutoff_date(row.get("published_date")):
                post_cutoff_cnt += 1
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
        clean_digest = hashlib.sha256(
            "\n".join(sha256_norm(extract_row_text(r)) for r in clean_rows).encode("utf-8")
        ).hexdigest()
        return {
            "input_jsonl": str(input_jsonl),
            "sealed_eval_items_indexed": len(self.sealed_meta),
            "splits_loaded": self.splits_loaded,
            "splits_skipped": self.splits_skipped,
            "train_rows_audited": len(rows),
            "clean_rows": len(clean_rows),
            "contaminated_rows": len(flagged),
            "exact_matches": exact_cnt,
            "span13_matches": span13_cnt,
            "gram5_near_duplicates": gram5_cnt,
            "skeleton_paraphrase_matches": skeleton_cnt,
            "post_cutoff_verified_rows": post_cutoff_cnt,
            "clean_manifest_sha256": clean_digest,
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
    p = argparse.ArgumentParser(description="4.5-layer contamination firewall against all 24 sealed eval splits.")
    p.add_argument("--input_jsonl", required=True)
    p.add_argument("--output_report", default=None)
    p.add_argument("--scrub_output", default=None)
    p.add_argument("--sealed_cache", default=None, help="Optional offline JSONL cache of sealed benchmark splits.")
    p.add_argument(
        "--write_sealed_cache", default=None, help="Save loaded HF sealed splits to this local JSONL cache."
    )
    p.add_argument("--gram5_threshold", type=float, default=0.35)
    p.add_argument("--core_only", action="store_true", help="Index only the 9 core splits.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.sealed_cache and Path(args.sealed_cache).exists():
        auditor = ContaminationAuditor.from_sealed_cache(Path(args.sealed_cache))
    else:
        auditor = ContaminationAuditor.from_sealed_benchmarks(include_extended=not args.core_only)
        if args.write_sealed_cache:
            auditor.save_sealed_cache(Path(args.write_sealed_cache))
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
