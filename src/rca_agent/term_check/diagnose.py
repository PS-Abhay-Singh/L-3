"""Checks on an index mapping, used by scripts/check_opensearch.py."""

from __future__ import annotations

from typing import Any

_NUMBER_TYPES = {"byte", "short", "integer", "long", "unsigned_long", "float", "double"}


def mapping_problems(mapping: dict[str, Any], chunk_field: str) -> list[str]:
    """What is wrong with the `_mapping` reply for the term check; an empty list means fine."""
    if not mapping:
        return ["The mapping reply was empty."]
    problems: list[str] = []
    for index, body in mapping.items():
        mappings = body.get("mappings") if isinstance(body, dict) else None
        props = mappings.get("properties") if isinstance(mappings, dict) else None
        if not isinstance(props, dict):
            problems.append(f"{index}: no field list found in the mapping.")
            continue
        content = props.get("content")
        if not isinstance(content, dict) or content.get("type") != "text":
            problems.append(f"{index}: 'content' should be a text field.")
        name = props.get("file_name")
        fields = name.get("fields") if isinstance(name, dict) else None
        keyword = fields.get("keyword") if isinstance(fields, dict) else None
        if not isinstance(keyword, dict):
            problems.append(f"{index}: 'file_name.keyword' is missing (needed for exact names).")
        chunk = props.get(chunk_field)
        if not isinstance(chunk, dict):
            problems.append(f"{index}: the chunk field '{chunk_field}' is missing.")
        elif chunk.get("type") not in _NUMBER_TYPES:
            problems.append(f"{index}: '{chunk_field}' should be a number field to sort chunks.")
    return problems
