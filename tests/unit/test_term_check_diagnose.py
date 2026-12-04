"""The mapping checks behind scripts/check_opensearch.py."""

from __future__ import annotations

from typing import Any

from rca_agent.term_check.diagnose import mapping_problems


def mapping(**props: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "content": {"type": "text"},
        "file_name": {"type": "text", "fields": {"keyword": {"type": "keyword"}}},
        "chunk_index": {"type": "integer"},
    }
    base.update(props)
    return {"finance_reports_lucene_v3": {"mappings": {"properties": base}}}


def test_the_expected_mapping_has_no_problems() -> None:
    assert mapping_problems(mapping(), "chunk_index") == []


def test_a_keyword_content_field_is_a_problem() -> None:
    problems = mapping_problems(mapping(content={"type": "keyword"}), "chunk_index")
    assert any("content" in p and "text" in p for p in problems)


def test_a_missing_file_name_keyword_is_a_problem() -> None:
    problems = mapping_problems(mapping(file_name={"type": "keyword"}), "chunk_index")
    assert any("file_name.keyword" in p for p in problems)


def test_a_missing_or_non_numeric_chunk_field_is_a_problem() -> None:
    gone = mapping()
    del gone["finance_reports_lucene_v3"]["mappings"]["properties"]["chunk_index"]
    assert any("chunk_index" in p for p in mapping_problems(gone, "chunk_index"))
    text = mapping_problems(mapping(chunk_index={"type": "text"}), "chunk_index")
    assert any("chunk_index" in p and "number" in p for p in text)


def test_every_index_behind_an_alias_is_checked_and_junk_is_survived() -> None:
    both = {**mapping(), "other_v2": {"mappings": {"properties": {}}}}
    assert any("other_v2" in p for p in mapping_problems(both, "chunk_index"))
    assert mapping_problems({}, "chunk_index")  # an empty reply is a problem, not a crash
    assert mapping_problems({"x": "junk"}, "chunk_index")
