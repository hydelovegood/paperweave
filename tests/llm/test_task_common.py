from __future__ import annotations

import pytest

from paperlab.llm.task_common import (
    TRUNCATION_MARKER,
    build_prompt_sections,
    classify_section_heading,
    normalize_section_heading,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("7 References", "references"),
        ("7. References", "references"),
        ("7.1.2 References:", "references"),
        ("7) References", "references"),
        ("IV. References", "references"),
        ("IX References", "references"),
        ("A.1 Appendix", "appendix"),
        ("A. Appendix", "appendix"),
        ("B.2 Supplementary Material", "supplementary material"),
        ("  3.2   Method  ", "method"),
        ("ABSTRACT", "abstract"),
        ("10. Acknowledgements.", "acknowledgements"),
        ("A Custom Study", "a custom study"),
    ],
)
def test_normalize_section_heading(raw: str, expected: str):
    assert normalize_section_heading(raw) == expected


@pytest.mark.parametrize(
    "heading",
    [
        "References",
        "7 References",
        "Bibliography",
        "Works Cited",
        "Acknowledgments",
        "Acknowledgements",
        "10. Acknowledgment",
        "Funding",
        "Conflict of Interest",
        "Competing Interests",
        "Author Contributions",
        "Ethics Statement",
        "Data Availability",
        "DATA AVAILABILITY",
    ],
)
def test_classify_section_heading_excludes_back_matter(heading: str):
    assert classify_section_heading(heading, has_abstract=True) == "exclude"
    assert classify_section_heading(heading, has_abstract=False) == "exclude"


def test_classify_section_heading_abstract_depends_on_has_abstract():
    assert classify_section_heading("Abstract", has_abstract=True) == "exclude"
    assert classify_section_heading("0. ABSTRACT", has_abstract=True) == "exclude"
    assert classify_section_heading("Abstract", has_abstract=False) == "core"


@pytest.mark.parametrize(
    "heading",
    [
        "Appendix",
        "Appendix A",
        "Appendix A: Additional Proofs",
        "A.1 Appendix",
        "B.2 Supplementary Material",
        "Supporting Information",
        "Technical Appendix",
    ],
)
def test_classify_section_heading_identifies_appendix(heading: str):
    assert classify_section_heading(heading, has_abstract=True) == "appendix"


def test_build_prompt_sections_prunes_non_core_and_duplicate_abstract():
    paper = {
        "title": "Sample Paper",
        "abstract": "Top-level abstract text.",
        "sections": [
            {"name": "Abstract", "text": "Duplicate abstract text.", "order": 1},
            {"name": "1 Introduction", "text": "Intro body.", "order": 2},
            {"name": "2 Method", "text": "Method body.", "order": 3},
            {"name": "Acknowledgments", "text": "Thanks to everyone.", "order": 4},
            {"name": "Funding", "text": "Grant 12345.", "order": 5},
            {"name": "Conflict of Interest", "text": "None.", "order": 6},
            {"name": "Competing Interests", "text": "None.", "order": 7},
            {"name": "Author Contributions", "text": "All authors contributed.", "order": 8},
            {"name": "Ethics Statement", "text": "Approved by IRB.", "order": 9},
            {"name": "Data Availability", "text": "On GitHub.", "order": 10},
            {"name": "7 References", "text": "[1] Ref one.\n[2] Ref two.", "order": 11},
            {"name": "Bibliography", "text": "Bib entries.", "order": 12},
            {"name": "Works Cited", "text": "Cited works.", "order": 13},
        ],
    }

    rendered = build_prompt_sections(paper, max_chars=10_000)

    assert rendered == "## 1 Introduction\nIntro body.\n\n## 2 Method\nMethod body."


def test_build_prompt_sections_retains_abstract_when_paper_abstract_empty():
    paper = {
        "title": "Sample Paper",
        "abstract": "   ",
        "sections": [
            {"name": "Abstract", "text": "Section abstract text.", "order": 1},
            {"name": "Introduction", "text": "Intro body.", "order": 2},
            {"name": "References", "text": "Ref list.", "order": 3},
        ],
    }

    rendered = build_prompt_sections(paper, max_chars=10_000)

    assert "## Abstract\nSection abstract text." in rendered
    assert "## Introduction\nIntro body." in rendered
    assert "References" not in rendered


def test_build_prompt_sections_prioritizes_core_over_appendix_under_budget():
    intro = "A" * 100
    method = "B" * 100
    appendix = "C" * 500
    paper = {
        "title": "Long Paper",
        "abstract": "Abstract.",
        "sections": [
            {"name": "1 Introduction", "text": intro, "order": 1},
            {"name": "Appendix A", "text": appendix, "order": 2},
            {"name": "2 Method", "text": method, "order": 3},
        ],
    }

    core_only = f"## 1 Introduction\n{intro}\n\n## 2 Method\n{method}"
    budget = len(core_only) + 60  # Enough for both core sections + partial appendix

    rendered = build_prompt_sections(paper, max_chars=budget)

    assert len(rendered) <= budget
    assert f"## 1 Introduction\n{intro}" in rendered
    assert f"## 2 Method\n{method}" in rendered
    assert "## Appendix A\n" in rendered
    assert TRUNCATION_MARKER in rendered
    assert appendix not in rendered


def test_build_prompt_sections_drops_appendix_when_core_fills_budget():
    intro = "A" * 120
    method = "B" * 120
    appendix = "C" * 200
    paper = {
        "title": "Long Paper",
        "abstract": "Abstract.",
        "sections": [
            {"name": "Introduction", "text": intro, "order": 1},
            {"name": "Method", "text": method, "order": 2},
            {"name": "Appendix A", "text": appendix, "order": 3},
        ],
    }

    budget = 200
    rendered = build_prompt_sections(paper, max_chars=budget)

    assert len(rendered) <= budget
    assert f"## Introduction\n{intro}" in rendered
    assert "## Method\n" in rendered
    assert TRUNCATION_MARKER in rendered
    assert "Appendix A" not in rendered


def test_build_prompt_sections_fallback_for_custom_headings_preserves_order():
    paper = {
        "title": "Custom Paper",
        "abstract": "Abstract.",
        "sections": [
            {"name": "Motivation and Context", "text": "First custom.", "order": 1},
            {"name": "The Weave Architecture", "text": "Second custom.", "order": 2},
            {"name": "Empirical Observations", "text": "Third custom.", "order": 3},
            {"name": "References", "text": "Excluded refs.", "order": 4},
        ],
    }

    rendered = build_prompt_sections(paper, max_chars=10_000)

    assert rendered == (
        "## Motivation and Context\nFirst custom.\n\n"
        "## The Weave Architecture\nSecond custom.\n\n"
        "## Empirical Observations\nThird custom."
    )


def test_build_prompt_sections_is_deterministic_and_handles_tiny_budget():
    paper = {
        "title": "Deterministic Paper",
        "abstract": "Abstract.",
        "sections": [
            {"name": "Introduction", "text": "X" * 500, "order": 1},
            {"name": "Appendix A", "text": "Y" * 500, "order": 2},
        ],
    }

    first = build_prompt_sections(paper, max_chars=150)
    second = build_prompt_sections(paper, max_chars=150)
    assert first == second
    assert len(first) <= 150

    tiny = build_prompt_sections(paper, max_chars=10)
    assert len(tiny) <= 10


def test_build_prompt_sections_rejects_non_positive_budget():
    with pytest.raises(ValueError, match="max_chars must be positive"):
        build_prompt_sections({"sections": [{"name": "Intro", "text": "hi"}]}, max_chars=0)
