from __future__ import annotations

from paperlab.enrich.pmc_client import parse_jats_xml
from paperlab.parsing.canonical import CanonicalPaper


def _sample_jats():
    return """<?xml version="1.0"?>
<article>
  <front>
    <journal-meta>
      <journal-title>The Lancet</journal-title>
    </journal-meta>
    <article-meta>
      <article-id pub-id-type="doi">10.1016/test.2024.001</article-id>
      <article-id pub-id-type="arxiv">2401.12345</article-id>
      <pub-date><year>2024</year></pub-date>
      <title-group>
        <article-title>A novel treatment for hypertension</article-title>
      </title-group>
      <contrib-group>
        <contrib>
          <name><given-names>Jane</given-names><surname>Smith</surname></name>
        </contrib>
        <contrib>
          <name><given-names>John</given-names><surname>Doe</surname></name>
        </contrib>
      </contrib-group>
      <abstract>
        <sec>
          <title>Background</title>
          <p>Hypertension is a major risk factor.</p>
        </sec>
        <sec>
          <title>Methods</title>
          <p>We conducted a randomized trial.</p>
        </sec>
        <sec>
          <title>Results</title>
          <p>Drug X lowered systolic BP by 12 mmHg.</p>
        </sec>
      </abstract>
    </article-meta>
  </front>
  <body>
    <sec>
      <title>Introduction</title>
      <p>Hypertension affects over 1 billion people worldwide.</p>
    </sec>
    <sec>
      <title>Methods</title>
      <p>We enrolled 500 patients across 12 centers.</p>
      <sec>
        <title>Statistical Analysis</title>
        <p>Power was set at 80% with alpha 0.05.</p>
      </sec>
    </sec>
    <sec>
      <title>Results</title>
      <p>The primary endpoint was achieved.</p>
    </sec>
  </body>
  <back>
    <ref-list>
      <ref>
        <element-citation publication-type="journal">
          <article-title>Previous work on BP</article-title>
          <source>Circulation</source>
          <year>2022</year>
        </element-citation>
      </ref>
    </ref-list>
  </back>
</article>"""


def test_parse_jats_extracts_title():
    paper = parse_jats_xml(_sample_jats())
    assert paper is not None
    assert paper.title == "A novel treatment for hypertension"


def test_parse_jats_extracts_journal_and_year():
    paper = parse_jats_xml(_sample_jats())
    assert paper.venue == "The Lancet"
    assert paper.year == 2024


def test_parse_jats_extracts_doi_and_arxiv():
    paper = parse_jats_xml(_sample_jats())
    assert paper.doi == "10.1016/test.2024.001"
    assert paper.arxiv_id == "2401.12345"


def test_parse_jats_extracts_structured_abstract():
    paper = parse_jats_xml(_sample_jats())
    assert "Background: Hypertension is a major risk factor." in paper.abstract
    assert "Results: Drug X lowered systolic BP by 12 mmHg." in paper.abstract


def test_parse_jats_extracts_authors():
    paper = parse_jats_xml(_sample_jats())
    assert len(paper.authors) == 2
    assert paper.authors[0]["name"] == "Jane Smith"
    assert paper.authors[1]["name"] == "John Doe"


def test_parse_jats_extracts_sections():
    paper = parse_jats_xml(_sample_jats())
    names = [s.name for s in paper.sections]
    assert "Introduction" in names
    assert "Methods" in names
    assert "Results" in names


def test_parse_jats_includes_subsection_text():
    paper = parse_jats_xml(_sample_jats())
    methods = [s for s in paper.sections if s.name == "Methods"][0]
    assert "Power was set at 80%" in methods.text


def test_parse_jats_extracts_references():
    paper = parse_jats_xml(_sample_jats())
    assert len(paper.references_raw) == 1
    assert "Previous work on BP" in paper.references_raw[0]


def test_parse_jats_source_is_pmc():
    paper = parse_jats_xml(_sample_jats())
    assert paper.source == "pmc"


def test_fetch_fulltext_xml_returns_xml_string(monkeypatch):
    from paperlab.enrich.pmc_client import fetch_fulltext_xml

    response = type("R", (), {
        "status_code": 200,
        "text": "<article><front></front></article>",
        "raise_for_status": lambda self: None,
    })()

    monkeypatch.setattr(
        "paperlab.enrich.pmc_client.get_json",
        lambda *args, **kwargs: response,
    )

    xml_text = fetch_fulltext_xml("PMC1234567")
    assert xml_text == "<article><front></front></article>"


def test_parse_jats_returns_none_on_invalid_xml():
    assert parse_jats_xml("not xml") is None
    result = parse_jats_xml("<empty/>")
    assert result is not None
    assert result.title == ""
    assert result.sections == []


def test_canonical_paper_accepts_medical_fields():
    paper = CanonicalPaper(
        source="pmc",
        paper_id="paper-test",
        title="Test",
        authors=[],
        abstract="",
        year=2024,
        venue="NEJM",
        doi=None,
        arxiv_id=None,
        sections=[],
        references_raw=[],
        full_text="",
        parse_quality=1.0,
        pmid="12345678",
        pmcid="PMC9876543",
        journal="NEJM",
        mesh_terms=["Hypertension", "Drug Therapy"],
        publication_type="Clinical Trial",
    )
    assert paper.pmid == "12345678"
    assert paper.pmcid == "PMC9876543"
    assert "Hypertension" in paper.mesh_terms

    d = paper.to_dict()
    assert d["pmid"] == "12345678"
    assert d["mesh_terms"] == ["Hypertension", "Drug Therapy"]


def test_parse_jats_sample_does_not_duplicate_subsection_as_top_level():
    paper = parse_jats_xml(_sample_jats())
    assert paper is not None
    assert [s.name for s in paper.sections] == ["Introduction", "Methods", "Results"]
    assert [s.order for s in paper.sections] == [1, 2, 3]
    assert "Statistical Analysis" not in [s.name for s in paper.sections]
    assert paper.full_text.count("Power was set at 80% with alpha 0.05.") == 1


def test_parse_jats_two_level_nested_sections_deduplicated():
    xml = """<?xml version="1.0"?>
<article>
  <body>
    <sec>
      <title>Introduction</title>
      <p>Intro paragraph one.</p>
    </sec>
    <sec>
      <title>Methods</title>
      <p>Methods overview paragraph.</p>
      <sec>
        <title>Participants</title>
        <p>Participants paragraph one.</p>
        <p>Participants paragraph two.</p>
      </sec>
      <sec>
        <title>Statistical Analysis</title>
        <p>Stats paragraph one.</p>
      </sec>
    </sec>
    <sec>
      <title>Results</title>
      <p>Results overview paragraph.</p>
      <sec>
        <title>Primary Outcome</title>
        <p>Primary outcome paragraph.</p>
      </sec>
    </sec>
  </body>
</article>"""
    paper = parse_jats_xml(xml)
    assert paper is not None
    assert [s.name for s in paper.sections] == ["Introduction", "Methods", "Results"]
    assert [s.order for s in paper.sections] == [1, 2, 3]

    methods = paper.sections[1]
    assert methods.text == (
        "Methods overview paragraph.\n\n"
        "## Participants\n\n"
        "Participants paragraph one.\n\n"
        "Participants paragraph two.\n\n"
        "## Statistical Analysis\n\n"
        "Stats paragraph one."
    )

    expected_paragraphs = [
        "Intro paragraph one.",
        "Methods overview paragraph.",
        "Participants paragraph one.",
        "Participants paragraph two.",
        "Stats paragraph one.",
        "Results overview paragraph.",
        "Primary outcome paragraph.",
    ]
    for paragraph in expected_paragraphs:
        assert sum(s.text.count(paragraph) for s in paper.sections) == 1
        assert paper.full_text.count(paragraph) == 1


def test_parse_jats_three_level_and_deep_nested_sections():
    xml = """<?xml version="1.0"?>
<article>
  <body>
    <sec>
      <title>Methods</title>
      <p>Level 1 paragraph.</p>
      <sec>
        <title>Study Design</title>
        <p>Level 2 paragraph.</p>
        <sec>
          <title>Randomization</title>
          <p>Level 3 paragraph.</p>
          <sec>
            <title>Stratification</title>
            <p>Level 4 paragraph.</p>
            <sec>
              <title>Site Blocks</title>
              <p>Level 5 paragraph.</p>
              <sec>
                <title>Seed Generation</title>
                <p>Level 6 paragraph.</p>
                <sec>
                  <title>Audit Trail</title>
                  <p>Level 7 paragraph.</p>
                </sec>
              </sec>
            </sec>
          </sec>
        </sec>
      </sec>
    </sec>
    <sec>
      <title>Discussion</title>
      <p>Discussion paragraph.</p>
    </sec>
  </body>
</article>"""
    paper = parse_jats_xml(xml)
    assert paper is not None
    assert [s.name for s in paper.sections] == ["Methods", "Discussion"]
    assert [s.order for s in paper.sections] == [1, 2]

    methods_text = paper.sections[0].text
    assert "## Study Design" in methods_text
    assert "### Randomization" in methods_text
    assert "#### Stratification" in methods_text
    assert "##### Site Blocks" in methods_text
    assert "###### Seed Generation" in methods_text
    assert "###### Audit Trail" in methods_text
    assert "####### Audit Trail" not in methods_text

    for level in range(1, 8):
        paragraph = f"Level {level} paragraph."
        assert sum(s.text.count(paragraph) for s in paper.sections) == 1
        assert paper.full_text.count(paragraph) == 1
    assert paper.full_text.count("Discussion paragraph.") == 1


def test_parse_jats_container_section_and_interleaved_siblings():
    xml = """<?xml version="1.0"?>
<article>
  <body>
    <sec>
      <title>Container Only</title>
      <sec>
        <title>Nested Child</title>
        <p>Nested child text.</p>
      </sec>
    </sec>
    <sec>
      <title>Interleaved</title>
      <p>Before subsection.</p>
      <sec>
        <title>Middle Sub</title>
        <p>Inside subsection.</p>
      </sec>
      <p>After subsection.</p>
    </sec>
  </body>
</article>"""
    paper = parse_jats_xml(xml)
    assert paper is not None
    assert [s.name for s in paper.sections] == ["Container Only", "Interleaved"]
    assert [s.order for s in paper.sections] == [1, 2]

    assert paper.sections[0].text == "## Nested Child\n\nNested child text."
    assert paper.sections[1].text == (
        "Before subsection.\n\n"
        "## Middle Sub\n\n"
        "Inside subsection.\n\n"
        "After subsection."
    )


def test_parse_jats_skips_empty_titles_and_whitespace_paragraphs():
    xml = """<?xml version="1.0"?>
<article>
  <body>
    <sec>
      <title>   </title>
      <p>   </p>
      <p>First valid paragraph.</p>
      <sec>
        <title>   </title>
        <p>   \n  </p>
        <p>Untitled subsection paragraph.</p>
      </sec>
    </sec>
    <sec>
      <title>Empty Section</title>
      <p>   </p>
    </sec>
  </body>
</article>"""
    paper = parse_jats_xml(xml)
    assert paper is not None
    assert len(paper.sections) == 1
    assert paper.sections[0].name == "Section 1"
    assert paper.sections[0].order == 1
    assert paper.sections[0].text == "First valid paragraph.\n\nUntitled subsection paragraph."
    assert "##" not in paper.sections[0].text


def test_parse_jats_body_without_sections_returns_empty_list():
    xml = """<?xml version="1.0"?>
<article>
  <body>
    <p>Standalone body paragraph without sec wrapper.</p>
  </body>
</article>"""
    paper = parse_jats_xml(xml)
    assert paper is not None
    assert paper.sections == []
    assert paper.full_text == ""

