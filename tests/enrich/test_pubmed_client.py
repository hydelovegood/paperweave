from __future__ import annotations

from paperlab.enrich.pubmed_client import _parse_esummary_json, _parse_pubmed_xml


def test_parse_pubmed_xml_extracts_fields():
    xml = """<?xml version="1.0"?>
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>12345678</PMID>
          <Article>
            <Journal>
              <Title>The Lancet</Title>
              <JournalIssue>
                <PubDate><Year>2024</Year></PubDate>
              </JournalIssue>
            </Journal>
            <ArticleTitle>A novel treatment for hypertension</ArticleTitle>
            <Abstract>
              <AbstractText Label="BACKGROUND">Hypertension is common.</AbstractText>
              <AbstractText Label="METHODS">We did an RCT.</AbstractText>
              <AbstractText Label="RESULTS">Drug X lowered BP by 10 mmHg.</AbstractText>
            </Abstract>
            <PublicationTypeList>
              <PublicationType>Journal Article</PublicationType>
              <PublicationType>Clinical Trial</PublicationType>
            </PublicationTypeList>
          </Article>
          <MeshHeadingList>
            <MeshHeading><DescriptorName>Hypertension</DescriptorName></MeshHeading>
            <MeshHeading><DescriptorName>Drug Therapy</DescriptorName></MeshHeading>
          </MeshHeadingList>
        </MedlineCitation>
        <PubmedData>
          <ArticleIdList>
            <ArticleId IdType="doi">10.1016/test.2024.001</ArticleId>
            <ArticleId IdType="pmc">PMC9876543</ArticleId>
          </ArticleIdList>
        </PubmedData>
      </PubmedArticle>
    </PubmedArticleSet>"""

    result = _parse_pubmed_xml(xml)

    assert result is not None
    assert result["pmid"] == "12345678"
    assert result["title"] == "A novel treatment for hypertension"
    assert result["journal"] == "The Lancet"
    assert result["year"] == 2024
    assert result["doi"] == "10.1016/test.2024.001"
    assert result["pmcid"] == "PMC9876543"
    assert result["publication_type"] == "Journal Article"
    assert "Hypertension" in result["mesh_terms"]
    assert "Drug Therapy" in result["mesh_terms"]


def test_parse_esearch_xml_extracts_id_list():
    from paperlab.enrich.pubmed_client import _parse_esearch_xml

    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <eSearchResult>
      <Count>1</Count>
      <RetMax>1</RetMax>
      <RetStart>0</RetStart>
      <IdList>
        <Id>41862772</Id>
      </IdList>
    </eSearchResult>
    """

    assert _parse_esearch_xml(xml) == ["41862772"]


def test_parse_pubmed_xml_returns_none_on_empty():
    result = _parse_pubmed_xml("<empty/>")
    assert result is None


def test_parse_pubmed_xml_handles_missing_fields():
    xml = """<?xml version="1.0"?>
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>99999</PMID>
          <Article>
            <Journal><Title>Some Journal</Title></Journal>
            <ArticleTitle>Minimal paper</ArticleTitle>
          </Article>
        </MedlineCitation>
      </PubmedArticle>
    </PubmedArticleSet>"""

    result = _parse_pubmed_xml(xml)

    assert result is not None
    assert result["pmid"] == "99999"
    assert result["doi"] is None
    assert result["pmcid"] is None
    assert result["mesh_terms"] == []
    assert result["abstract"] is None
    assert result["publication_type"] is None


def test_resolve_by_doi_with_mock(monkeypatch):
    from paperlab.enrich import pubmed_client

    search_response = type("R", (), {
        "status_code": 200,
        "text": """<?xml version="1.0"?><eSearchResult><IdList><Id>11111</Id></IdList></eSearchResult>""",
        "json": lambda self: {},
        "raise_for_status": lambda self: None,
    })()

    fetch_xml = """<?xml version="1.0"?>
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>11111</PMID>
          <Article>
            <Journal><Title>NEJM</Title>
              <JournalIssue><PubDate><Year>2025</Year></PubDate></JournalIssue>
            </Journal>
            <ArticleTitle>Test paper</ArticleTitle>
          </Article>
        </MedlineCitation>
        <PubmedData>
          <ArticleIdList>
            <ArticleId IdType="doi">10.1056/test</ArticleId>
          </ArticleIdList>
        </PubmedData>
      </PubmedArticle>
    </PubmedArticleSet>"""

    fetch_response = type("R", (), {
        "status_code": 200,
        "text": fetch_xml,
        "json": lambda self: {},
        "raise_for_status": lambda self: None,
    })()

    call_count = [0]

    def fake_get_json(url, **kwargs):
        call_count[0] += 1
        if "esearch" in url:
            return search_response
        return fetch_response

    monkeypatch.setattr("paperlab.enrich.pubmed_client.get_json", fake_get_json)

    result = pubmed_client.resolve_by_doi("10.1056/test")
    assert result is not None
    assert result["pmid"] == "11111"
    assert result["doi"] == "10.1056/test"
    assert call_count[0] == 2


def test_resolve_by_doi_not_found(monkeypatch):
    from paperlab.enrich import pubmed_client

    response = type("R", (), {
        "status_code": 200,
        "text": """<?xml version="1.0"?><eSearchResult><IdList></IdList></eSearchResult>""",
        "json": lambda self: {},
        "raise_for_status": lambda self: None,
    })()

    monkeypatch.setattr(
        "paperlab.enrich.pubmed_client.get_json",
        lambda *a, **kw: response,
    )

    result = pubmed_client.resolve_by_doi("10.0000/nonexistent")
    assert result is None


def test_get_forward_citations_with_mock(monkeypatch):
    from paperlab.enrich import pubmed_client

    elink_response = type("R", (), {
        "status_code": 200,
        "text": "",
        "json": lambda self: {
            "linksets": [{
                "linksetdbs": [{
                    "db": "pubmed_pubmed_citedin",
                    "links": ["22222", "33333"],
                }]
            }]
        },
        "raise_for_status": lambda self: None,
    })()

    esummary_payload = {
        "result": {
            "uids": ["22222", "33333"],
            "22222": {
                "uid": "22222",
                "title": "Citing paper A",
                "fulljournalname": "The New England Journal of Medicine",
                "source": "NEJM",
                "pubdate": "2024 Jan 15",
                "articleids": [
                    {"idtype": "pubmed", "value": "22222"},
                    {"idtype": "doi", "value": "10.1056/citerA"},
                ],
            },
            "33333": {
                "uid": "33333",
                "title": "Citing paper B",
                "source": "JAMA",
                "pubdate": "2025 Mar",
                "articleids": [
                    {"idtype": "doi", "value": "10.1001/citerB"},
                ],
            },
        }
    }

    batch_response = type("R", (), {
        "status_code": 200,
        "text": "",
        "json": lambda self: esummary_payload,
        "raise_for_status": lambda self: None,
    })()

    calls = []

    def fake_get_json(url, **kwargs):
        calls.append((url, kwargs.get("params")))
        if "elink" in url:
            return elink_response
        return batch_response

    monkeypatch.setattr("paperlab.enrich.pubmed_client.get_json", fake_get_json)

    results = pubmed_client.get_forward_citations("11111", 2024, 2025, 10, api_key="test-key")
    assert len(calls) == 2
    assert calls[1][0].endswith("/esummary.fcgi")
    assert calls[1][1] == {
        "db": "pubmed",
        "id": "22222,33333",
        "retmode": "json",
        "api_key": "test-key",
    }
    assert results == [
        {
            "pmid": "22222",
            "doi": "10.1056/citerA",
            "title": "Citing paper A",
            "journal": "The New England Journal of Medicine",
            "year": 2024,
        },
        {
            "pmid": "33333",
            "doi": "10.1001/citerB",
            "title": "Citing paper B",
            "journal": "JAMA",
            "year": 2025,
        },
    ]


def test_get_forward_citations_year_filter(monkeypatch):
    from paperlab.enrich import pubmed_client

    elink_response = type("R", (), {
        "status_code": 200,
        "text": "",
        "json": lambda self: {
            "linksets": [{
                "linksetdbs": [{
                    "db": "pubmed_pubmed_citedin",
                    "links": ["22222", "33333", "44444"],
                }]
            }]
        },
        "raise_for_status": lambda self: None,
    })()

    esummary_payload = {
        "result": {
            "uids": ["22222", "33333", "44444"],
            "22222": {
                "uid": "22222",
                "title": "Old citing paper",
                "fulljournalname": "NEJM",
                "pubdate": "2023 Dec",
                "articleids": [],
            },
            "33333": {
                "uid": "33333",
                "title": "New citing paper",
                "fulljournalname": "JAMA",
                "pubdate": "2025",
                "articleids": [],
            },
            "44444": {
                "uid": "44444",
                "title": "No year paper",
                "fulljournalname": "Lancet",
                "pubdate": "",
                "articleids": [],
            },
        }
    }

    batch_response = type("R", (), {
        "status_code": 200,
        "text": "",
        "json": lambda self: esummary_payload,
        "raise_for_status": lambda self: None,
    })()

    def fake_get_json(url, **kwargs):
        if "elink" in url:
            return elink_response
        return batch_response

    monkeypatch.setattr("paperlab.enrich.pubmed_client.get_json", fake_get_json)

    results = pubmed_client.get_forward_citations("11111", 2024, 2026, 10)
    assert len(results) == 1
    assert results[0]["pmid"] == "33333"
    assert results[0]["year"] == 2025


def test_get_forward_citations_no_links(monkeypatch):
    from paperlab.enrich import pubmed_client

    response = type("R", (), {
        "status_code": 200,
        "text": "",
        "json": lambda self: {"linksets": [{"linksetdbs": []}]},
        "raise_for_status": lambda self: None,
    })()

    monkeypatch.setattr(
        "paperlab.enrich.pubmed_client.get_json",
        lambda *a, **kw: response,
    )

    results = pubmed_client.get_forward_citations("11111", 2024, 2026, 10)
    assert results == []


def test_get_forward_citations_handles_invalid_json(monkeypatch):
    import json

    from paperlab.enrich import pubmed_client

    elink_response = type("R", (), {
        "status_code": 200,
        "text": "",
        "json": lambda self: {
            "linksets": [{
                "linksetdbs": [{
                    "db": "pubmed_pubmed_citedin",
                    "links": ["22222"],
                }]
            }]
        },
        "raise_for_status": lambda self: None,
    })()

    def bad_json(self):
        raise json.JSONDecodeError("Expecting value", "<html>error</html>", 0)

    bad_response = type("R", (), {
        "status_code": 200,
        "text": "<html>error</html>",
        "json": bad_json,
        "raise_for_status": lambda self: None,
    })()

    def fake_get_json(url, **kwargs):
        if "elink" in url:
            return elink_response
        return bad_response

    monkeypatch.setattr("paperlab.enrich.pubmed_client.get_json", fake_get_json)

    results = pubmed_client.get_forward_citations("11111", 2024, 2026, 10)
    assert results == []


def test_get_forward_citations_batches_50_pmids(monkeypatch):
    from paperlab.enrich import pubmed_client

    citing_ids = [str(10000 + i) for i in range(55)]
    elink_response = type("R", (), {
        "status_code": 200,
        "text": "",
        "json": lambda self: {
            "linksets": [{
                "linksetdbs": [{
                    "db": "pubmed_pubmed_citedin",
                    "links": citing_ids,
                }]
            }]
        },
        "raise_for_status": lambda self: None,
    })()

    esummary_batches = []

    def fake_get_json(url, **kwargs):
        if "elink" in url:
            return elink_response
        assert url.endswith("/esummary.fcgi")
        assert kwargs["params"]["retmode"] == "json"
        batch_ids = kwargs["params"]["id"].split(",")
        esummary_batches.append(batch_ids)
        result_map = {"uids": batch_ids}
        for uid in batch_ids:
            result_map[uid] = {
                "uid": uid,
                "title": f"Paper {uid}",
                "fulljournalname": "Journal",
                "pubdate": "2025 Jan",
                "articleids": [],
            }
        return type("R", (), {
            "status_code": 200,
            "json": lambda self, payload={"result": result_map}: payload,
            "raise_for_status": lambda self: None,
        })()

    monkeypatch.setattr("paperlab.enrich.pubmed_client.get_json", fake_get_json)

    results = pubmed_client.get_forward_citations("11111", 2024, 2026, 60)
    assert [len(b) for b in esummary_batches] == [50, 5]
    assert len(results) == 55


def test_parse_esummary_json_extracts_fields_and_fallbacks():
    payload = {
        "result": {
            "uids": ["100", "200"],
            "100": {
                "uid": "100",
                "title": "Paper 100",
                "fulljournalname": "The Lancet",
                "source": "Lancet",
                "pubdate": "2024 Oct 12",
                "articleids": [
                    {"idtype": "pubmed", "value": "100"},
                    {"idtype": "doi", "value": "10.1016/p100"},
                ],
            },
            "200": {
                "uid": "200",
                "title": "Paper 200",
                "fulljournalname": "",
                "source": "BMJ",
                "pubdate": "2025 Spring",
                "articleids": [
                    {"idtype": "pubmed", "value": "200"},
                ],
            },
        }
    }

    results = _parse_esummary_json(payload)
    assert results == [
        {
            "pmid": "100",
            "doi": "10.1016/p100",
            "title": "Paper 100",
            "journal": "The Lancet",
            "year": 2024,
        },
        {
            "pmid": "200",
            "doi": None,
            "title": "Paper 200",
            "journal": "BMJ",
            "year": 2025,
        },
    ]


def test_parse_esummary_json_handles_missing_and_malformed_fields():
    payload = {
        "result": {
            "uids": ["300", "400"],
            "300": {
                "uid": "300",
                "pubdate": "not-a-year",
                "articleids": "unexpected",
            },
            # "400" intentionally missing
        }
    }

    results = _parse_esummary_json(payload)
    assert results == [{
        "pmid": "300",
        "doi": None,
        "title": None,
        "journal": None,
        "year": None,
    }]
    assert _parse_esummary_json({}) == []
    assert _parse_esummary_json({"result": None}) == []
    assert _parse_esummary_json("not-a-dict") == []


def test_resolve_by_title_still_uses_efetch_xml_with_biomed_fields(monkeypatch):
    from paperlab.enrich import pubmed_client

    search_response = type("R", (), {
        "status_code": 200,
        "text": """<?xml version="1.0"?><eSearchResult><IdList><Id>55555</Id></IdList></eSearchResult>""",
        "raise_for_status": lambda self: None,
    })()

    fetch_xml = """<?xml version="1.0"?>
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>55555</PMID>
          <Article>
            <Journal><Title>Nature Medicine</Title>
              <JournalIssue><PubDate><Year>2025</Year></PubDate></JournalIssue>
            </Journal>
            <ArticleTitle>Biomedical Study</ArticleTitle>
            <Abstract><AbstractText>Summary text.</AbstractText></Abstract>
            <PublicationTypeList><PublicationType>Clinical Trial</PublicationType></PublicationTypeList>
          </Article>
          <MeshHeadingList>
            <MeshHeading><DescriptorName>Oncology</DescriptorName></MeshHeading>
          </MeshHeadingList>
        </MedlineCitation>
        <PubmedData>
          <ArticleIdList>
            <ArticleId IdType="doi">10.1038/test</ArticleId>
            <ArticleId IdType="pmc">PMC1234567</ArticleId>
          </ArticleIdList>
        </PubmedData>
      </PubmedArticle>
    </PubmedArticleSet>"""

    fetch_response = type("R", (), {
        "status_code": 200,
        "text": fetch_xml,
        "raise_for_status": lambda self: None,
    })()

    calls = []

    def fake_get_json(url, **kwargs):
        calls.append((url, kwargs.get("params")))
        if "esearch" in url:
            return search_response
        return fetch_response

    monkeypatch.setattr("paperlab.enrich.pubmed_client.get_json", fake_get_json)

    result = pubmed_client.resolve_by_title("Biomedical Study")
    assert calls[1][0].endswith("/efetch.fcgi")
    assert calls[1][1]["retmode"] == "xml"
    assert result["pmcid"] == "PMC1234567"
    assert result["publication_type"] == "Clinical Trial"
    assert result["mesh_terms"] == ["Oncology"]
    assert result["abstract"] == "Summary text."
