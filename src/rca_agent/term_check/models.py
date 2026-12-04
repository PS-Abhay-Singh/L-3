"""Request and result shapes for the term check."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

MAX_TERMS = 20
MAX_TERM_CHARS = 200
MAX_FILE_NAME_CHARS = 200

_FILE_NAME = re.compile(r"[A-Za-z0-9._ -]+")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


class TermCheckRequest(BaseModel):
    file_name: str
    terms: list[str]

    @field_validator("file_name")
    @classmethod
    def _file_name(cls, value: str) -> str:
        name = value.strip()
        if not name or len(name) > MAX_FILE_NAME_CHARS:
            raise ValueError(f"The file name must be 1 to {MAX_FILE_NAME_CHARS} characters.")
        if not _FILE_NAME.fullmatch(name):
            raise ValueError("The file name may only use letters, digits, dot, space, - and _.")
        return name

    @field_validator("terms")
    @classmethod
    def _terms(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for raw in values:
            term = raw.strip()
            if not term or term in cleaned:
                continue  # blank lines and repeats are dropped, order is kept
            if len(term) > MAX_TERM_CHARS:
                raise ValueError(f"A term may be at most {MAX_TERM_CHARS} characters.")
            if _CONTROL.search(term):
                raise ValueError("A term cannot contain control or line-break characters.")
            cleaned.append(term)
        if not cleaned:
            raise ValueError("Give at least one term.")
        if len(cleaned) > MAX_TERMS:
            raise ValueError(f"At most {MAX_TERMS} terms per check.")
        return cleaned


class TermMatch(BaseModel):
    chunks: list[int]  # one chunk number, or two when the phrase crosses a chunk boundary
    snippet: str  # about 200 characters; the matched words are wrapped in **bold**


Method = Literal["phrase", "variant", "joined", "none"]


class TermResult(BaseModel):
    term: str
    found: bool
    match_count: int = 0  # chunks that contain the term
    matches: list[TermMatch] = Field(default_factory=list)
    variants_tried: list[str] = Field(default_factory=list)
    method: Method = "none"
    cut_off: bool = False  # the file was longer than the chunk cap, so "not found" is partial


class TermCheckResponse(BaseModel):
    file_name: str
    file_found: bool
    matched_file: str | None = None
    ambiguous_files: list[str] = Field(default_factory=list)
    terms: list[TermResult] = Field(default_factory=list)
    chunks_scanned: int | None = None
    warnings: list[str] = Field(default_factory=list)
