#!/usr/bin/env python
"""Unit tests for the v5.0/v6.0 multi-domain RLVR prompt generator and strict programmatic verifiers."""

import json

import pytest

from scripts.ft_meta.build_v5_rlvr_prompts import (
    _prompt_dedup_keys,
    generate_multiconstraint_if_prompts,
    generate_programmatic_if_prompts,
    verify_programmatic_if,
    verify_rlvr_completion,
)


def test_generate_programmatic_if_prompts_covers_all_10_types():
    prompts = generate_programmatic_if_prompts(50, seed=2026)
    assert len(prompts) == 50
    types = {json.loads(p["answer"])["type"] for p in prompts}
    assert len(types) == 10
    assert all(p["effort"] == "low" and p["verifier"] == "if_constraints" for p in prompts)


def test_all_10_programmatic_if_verifiers_accept_valid_and_reject_invalid_and_boxed():
    cases = [
        (
            {"type": "exact_bullets", "k": 3},
            "- First point explains intake.\n- Second point covers turbine drag.\n- Third point notes maintenance.",
            "- Only one point.",
        ),
        (
            {"type": "word_bounds_kw", "lo": 10, "hi": 25, "kw": "stability", "min_cnt": 2},
            "Thermal stability governs lifetime while chemical stability limits degradation under humid outdoor operating conditions.",
            "Too short stability.",
        ),
        (
            {"type": "forb_paras", "forb": ["very", "really"], "n_para": 2},
            "Estuaries exhibit strong bidirectional currents across tidal cycles.\n\nEngineers balance turbine solidity with fish passage safety.",
            "This is very important.\n\nSecond paragraph.",
        ),
        (
            {"type": "strict_json", "keys": ["topic", "primary_challenge", "mitigation", "key_metric"]},
            json.dumps(
                {"topic": "LDPC", "primary_challenge": "latency", "mitigation": "layered", "key_metric": "BER"}
            ),
            '```json\n{"topic":"LDPC","primary_challenge":"x","mitigation":"y","key_metric":"z"}\n```',
        ),
        (
            {"type": "title_closer", "closer": "Summary complete.", "max_words": 40},
            "<<Tidal Turbines>>\nCoastal estuaries concentrate predictable kinetic flux. Summary complete.",
            "Missing title line. Summary complete.",
        ),
        (
            {"type": "exact_sentences_phrase", "n_sent": 3, "phrase": "In practice,"},
            "Perovskite cells achieve 25.4 percent efficiency. In practice, moisture degrades grain boundaries rapidly. Encapsulation layers mitigate ingress.",
            "Only one sentence. In practice, too short.",
        ),
        (
            {"type": "caps_header_numbered", "k": 3},
            "THERMAL RUNAWAY CONTROLS\n1. Use separator shutdown coatings.\n2. Monitor cell voltages continuously.\n3. Vent gases away from cabins.",
            "Thermal Runaway Controls\n1. Lowercase header should fail.\n2. Item two.\n3. Item three.",
        ),
        (
            {"type": "no_comma_star_bullets", "k": 3},
            "* First bullet avoids forbidden punctuation.\n* Second bullet stays clean.\n* Third bullet finishes cleanly.",
            "* First bullet, includes comma.\n* Second bullet.\n* Third bullet.",
        ),
        (
            {"type": "two_h2_sections", "h1": "Overview", "h2": "Engineering Tradeoffs", "min_words": 20},
            "## Overview\nSuperconducting magnets require cryogenic helium cooling to maintain zero electrical resistance across coils.\n\n## Engineering Tradeoffs\nQuench detection heaters dump stored magnetic energy quickly to avoid local thermal damage.",
            "## Overview\nShort.\n\n## Wrong Header\nToo short.",
        ),
        (
            {"type": "opener_closer_maxw", "opener": "Technical note:", "closer": "Verified.", "max_words": 30},
            "Technical note: Adaptive optics correct atmospheric wavefront distortion using deformable mirrors in real time. Verified.",
            "Wrong opener: Adaptive optics correct distortion. Verified.",
        ),
    ]
    for spec, good, bad in cases:
        s_json = json.dumps(spec)
        assert verify_programmatic_if(good, s_json) == 1.0, f"Failed good case for {spec['type']}"
        assert verify_programmatic_if(bad, s_json) == 0.0, f"Accepted bad case for {spec['type']}"
        assert verify_programmatic_if(good + " \\boxed{1}", s_json) == 0.0, f"Accepted boxed leak for {spec['type']}"


def test_verify_rlvr_completion_enforces_closed_content_and_domain_rules():
    math_item = {"domain": "openr1_math_low", "verifier": "math_symbolic", "answer": "42"}
    # Truncated to=self with empty content MUST score 0 even if reasoning contains \boxed{42}
    assert verify_rlvr_completion(math_item, "The answer is \\boxed{42}", "") == 0.0
    assert verify_rlvr_completion(math_item, "thinking", "Therefore \\boxed{42}.") == 1.0
    assert verify_rlvr_completion(math_item, "thinking", "Therefore \\boxed{42.5}.") == 0.0

    phys_item = {"domain": "firecrawl_physics_brawl_med", "verifier": "math_symbolic", "answer": "9.81"}
    assert verify_rlvr_completion(phys_item, "", "We get \\boxed{g \\approx 9.8\\,\\text{m/s^2}}.") == 1.0

    mcq_item = {"domain": "osr2_science_mcq_med", "verifier": "mcq_letter", "answer": "C"}
    assert verify_rlvr_completion(mcq_item, "", "The answer is \\boxed{C}.") == 1.0
    assert verify_rlvr_completion(mcq_item, "\\boxed{C}", "") == 0.0

    code_item = {"domain": "code_ace_low", "verifier": "python_exec", "answer": "", "tests": ["assert add(2, 3) == 5"]}
    assert verify_rlvr_completion(code_item, "", "```python\ndef add(a, b):\n    return a + b\n```") == 1.0
    assert verify_rlvr_completion(code_item, "", "```python\ndef add(a, b):\n    return a - b\n```") == 0.0


def test_multiconstraint_if_prompts_and_verifiers_cover_all_6_compound_types():
    prompts = generate_multiconstraint_if_prompts(30, seed=2027)
    assert len(prompts) == 30
    assert all(p["domain"] == "rlvr_if_multi_low" for p in prompts)

    # Test compound strict JSON with word bounds and no commas inside values
    spec_json = json.dumps(
        {
            "type": "multi",
            "checks": [
                {
                    "type": "strict_json_vals",
                    "keys": ["topic", "bottleneck", "mitigation", "metric"],
                    "min_w": 6,
                    "max_w": 18,
                    "no_commas": True,
                },
                {"type": "no_forbidden", "forb": ["very"]},
            ],
        }
    )
    good_j = json.dumps(
        {
            "topic": "Perovskite solar cells under humid outdoor conditions",
            "bottleneck": "Moisture ingress rapidly degrades halide crystal grain boundaries",
            "mitigation": "Glass lamination and hydrophobic polymer barrier coatings block vapor",
            "metric": "Retained power conversion efficiency after damp heat aging",
        }
    )
    bad_comma = good_j.replace("halide crystal", "halide, crystal")
    bad_forb = good_j.replace("rapidly", "very rapidly")
    assert verify_programmatic_if(good_j, spec_json) == 1.0
    assert verify_programmatic_if(bad_comma, spec_json) == 0.0
    assert verify_programmatic_if(bad_forb, spec_json) == 0.0

    # Test compound CAPS heading + numbered list + closer + no commas
    spec_caps = json.dumps(
        {
            "type": "multi",
            "checks": [
                {"type": "caps_numbered_closer", "k": 3, "closer": "End of checklist."},
                {"type": "no_commas_anywhere"},
            ],
        }
    )
    good_c = (
        "THERMAL CONTROL CHECKLIST\n"
        "1. Monitor cell temperatures continuously.\n"
        "2. Isolate faulted modules immediately.\n"
        "3. Vent hot gases outside cabins.\n"
        "End of checklist."
    )
    assert verify_programmatic_if(good_c, spec_caps) == 1.0
    assert verify_programmatic_if(good_c.replace("hot gases", "hot, gases"), spec_caps) == 0.0


def test_prompt_dedup_keys_catches_rewrapped_duplicates_without_false_positives():
    # Two distinct math problems with identical wrapper prefix MUST NOT collide
    m1 = (
        "Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\n"
        "Find the sum of all prime factors of 2026."
    )
    m2 = (
        "Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\n"
        "Find the smallest integer n such that n^2 > 500."
    )
    assert not (_prompt_dedup_keys(m1) & _prompt_dedup_keys(m2))

    # Same AceCode problem under v5 wrapper vs v7 function-completion wrapper MUST collide
    q_code = "def longest_palindrome(s: str) -> str:\n    '''Return the longest palindromic substring.'''"
    c_v5 = (
        "Write a clean, self-contained Python solution for the following task. "
        "Put your complete Python code inside a single ```python ... ``` code block.\n\n"
        f"{q_code}\n\nExample test:\nassert longest_palindrome('babad') in ('bab', 'aba')"
    )
    c_v7 = (
        "Complete the following Python function cleanly and accurately. "
        "Return the complete function implementation inside a single ```python ... ``` code block.\n\n"
        f"{q_code}\n\nExample test:\nassert longest_palindrome('babad') in ('bab', 'aba')"
    )
    assert _prompt_dedup_keys(c_v5) & _prompt_dedup_keys(c_v7)
    assert _prompt_dedup_keys(c_v5) & _prompt_dedup_keys(q_code)

    # Same OSR2 science problem under different suffix instructions MUST collide
    q_sci = "Consider a spin-1/2 particle in a uniform magnetic field along the z-axis with Larmor frequency omega."
    s_v5 = q_sci + "\n\nSelect the single best answer and write ONLY the letter."
    s_v7 = q_sci + "\n\nReason carefully step by step, then put ONLY the single capital letter inside \\boxed{}."
    assert _prompt_dedup_keys(s_v5) & _prompt_dedup_keys(s_v7)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
