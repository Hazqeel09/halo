#!/usr/bin/env python
"""Clean-checkout stock-vLLM evaluator for the 12-benchmark unconstrained 16K Muse-Glimmer-30B suite (N=3,791).

Thin canonical CLI entrypoint delegating directly to eval_v15_clean12_vllm so grader_sha256, fixed symmetric graders,
HuggingFace Hub adapter auto-resolution, and multi-seed unconstrained evaluation remain bit-identical."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.ft_meta.eval_v15_clean12_vllm import (  # noqa: E402, F401
    BASE_MODEL_ID,
    BASE_MODEL_REV,
    BENCH_BUDGETS,
    GENERAL_GUARD_BENCHMARKS,
    PRIMARY_POOL_BENCHMARKS,
    V15_CLEAN12_BENCHMARKS as CLEAN12_BENCHMARKS,
    load_v15_clean12_suite as load_clean12_suite,
    main,
)

if __name__ == "__main__":
    raise SystemExit(main())
