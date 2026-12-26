from __future__ import annotations

import time
from pathlib import Path

import fitz
import pytest

from paperlab.parsing.pymupdf_parser import (
    MAX_HEADING_LENGTH,
    SECTION_RE,
    _extract_abstract,
    _is_section_heading,
    _split_sections,
    parse_pdf,
)


@pytest.mark.parametrize(
    "heading",
    [
        "1 Introduction",
        "1. Introduction",
        "2.1 Related Work",
        "2.3 Methods",
        "2.3. Results",
        "  3 Experiments  ",
        "Appendix A",
        "appendix b: additional proofs",
    ],
)
def test_is_section_heading_matches_standard_headings(heading: str) -> None:
    assert _is_section_heading(heading) is True


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "Introduction without leading number",
        "1.2.3 Introduction",
        "2024 Experiments " + ("a" * MAX_HEADING_LENGTH),
        "1 Introduction " + ("x" * MAX_HEADING_LENGTH),
    ],
)
def test_is_section_heading_rejects_non_headings_and_long_blocks(text: str) -> None:
    assert _is_section_heading(text) is False


def test_long_digit_block_matches_in_milliseconds() -> None:
    payload = ("0" * 30_000) + " x"

    start = time.perf_counter()
    assert _is_section_heading(payload) is False
    helper_elapsed = time.perf_counter() - start
    assert helper_elapsed < 0.05

    start = time.perf_counter()
    assert SECTION_RE.match(payload) is None
    regex_elapsed = time.perf_counter() - start
    assert regex_elapsed < 0.05


def test_extract_abstract_and_split_sections_preserve_boundaries() -> None:
    long_date_paragraph = "2024 Experiments showed consistent improvements across benchmarks. " + ("x" * 180)
    elements = [
        "Paper Title",
        "Abstract",
        "First abstract sentence.",
        long_date_paragraph,
        "1 Introduction",
        "Intro body text.",
        "2.1 Related Work",
        "Related work body.",
        "Appendix A",
        "Additional proof details.",
    ]

    abstract = _extract_abstract(elements)
    assert abstract == f"First abstract sentence. {long_date_paragraph}"

    sections = _split_sections(elements)
    assert [section.name for section in sections] == [
        "Heading",
        "1 Introduction",
        "2.1 Related Work",
        "Appendix A",
    ]
    assert sections[1].text == "Intro body text."
    assert sections[2].text == "Related work body."
    assert sections[3].text == "Additional proof details."


def _write_benchmark_pdf(path: Path, n_digits: int) -> None:
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Abstract")
    p1.insert_text((72, 140), "We study linear-time parsing.")
    p1.insert_text((72, 220), "1 Introduction")
    p1.insert_text((72, 290), "Hello world.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "2.1 Related Work")
    p2.insert_text((72, 140), "Prior work overview.")
    p3 = doc.new_page(width=200_000, height=800)
    p3.insert_text((72, 72), ("0" * n_digits) + " x", fontsize=4)
    doc.save(path)
    doc.close()


def test_parse_pdf_handles_30000_digit_block_in_linear_time(tmp_path: Path) -> None:
    small_pdf = tmp_path / "small.pdf"
    large_pdf = tmp_path / "large.pdf"
    _write_benchmark_pdf(small_pdf, 2_000)
    _write_benchmark_pdf(large_pdf, 30_000)

    t0 = time.perf_counter()
    small_paper = parse_pdf(small_pdf)
    small_elapsed = time.perf_counter() - t0

    t0 = time.perf_counter()
    large_paper = parse_pdf(large_pdf)
    large_elapsed = time.perf_counter() - t0

    assert small_paper.source == "pymupdf"
    assert large_paper.source == "pymupdf"
    assert "We study linear-time parsing." in large_paper.abstract
    assert abs(large_elapsed - small_elapsed) < 0.5
