"""The term-check search logic, with a fake OpenSearch (no HTTP)."""

from __future__ import annotations

from rca_agent.term_check.checker import check_terms, variants
from rca_agent.term_check.client import HL_CLOSE, HL_OPEN, Chunk, RawHit
from rca_agent.term_check.models import TermCheckRequest, TermCheckResponse


class FakeIndex:
    """A few files of chunks. Phrase search is strict (case-sensitive, split on spaces), like a
    keyword-ish analyzer, so the variant and joined-text fallbacks have something to fix."""

    def __init__(self, files: dict[str, list[str]], cap: int | None = None) -> None:
        self.files = files
        self.cap = cap
        self.phrase_calls: list[tuple[str, list[str]]] = []
        self.chunk_fetches = 0

    async def find_files(self, name: str) -> list[str]:
        if name in self.files:
            return [name]
        return sorted(f for f in self.files if f.startswith(name))

    async def phrase_search(self, file_name: str, phrases: list[str]) -> tuple[int, list[RawHit]]:
        self.phrase_calls.append((file_name, list(phrases)))
        found: list[RawHit] = []
        for number, text in enumerate(self.files[file_name], start=1):
            tokens = text.split()
            for phrase in phrases:
                words = phrase.split()
                for i in range(len(tokens) - len(words) + 1):
                    if tokens[i : i + len(words)] == words:
                        marked = text.replace(phrase, f"{HL_OPEN}{phrase}{HL_CLOSE}", 1)
                        found.append(RawHit(chunk=number, snippet=marked))
                        break
                else:
                    continue
                break
        return len(found), found[:5]

    async def iter_chunks(self, file_name: str) -> tuple[list[Chunk], bool]:
        self.chunk_fetches += 1
        texts = self.files[file_name]
        if self.cap is not None and len(texts) > self.cap:
            return [Chunk(i, t) for i, t in enumerate(texts[: self.cap], start=1)], True
        return [Chunk(i, t) for i, t in enumerate(texts, start=1)], False


def request(*terms: str, file_name: str = "70241.pdf") -> TermCheckRequest:
    return TermCheckRequest(file_name=file_name, terms=list(terms))


async def run(
    index: FakeIndex, *terms: str, file_name: str = "70241.pdf", max_snippets: int = 5
) -> TermCheckResponse:
    return await check_terms(index, request(*terms, file_name=file_name), max_snippets=max_snippets)


DOC = {"70241.pdf": ["intro text", "the senior notes are due", "other", "more senior notes here"]}


# --- found ------------------------------------------------------------------------------------


async def test_a_phrase_in_the_text_is_found_with_chunks_and_a_snippet() -> None:
    result = await run(FakeIndex(DOC), "senior notes")
    assert result.file_found and result.matched_file == "70241.pdf"
    (term,) = result.terms
    assert term.found and term.method == "phrase" and term.match_count == 2
    assert [m.chunks for m in term.matches] == [[2], [4]]
    assert "the **senior notes** are due" in term.matches[0].snippet
    assert term.variants_tried == [] and result.chunks_scanned is None


async def test_results_keep_the_order_the_terms_were_given_in() -> None:
    result = await run(FakeIndex(DOC), "other", "senior notes")
    assert [t.term for t in result.terms] == ["other", "senior notes"]


async def test_a_prefix_file_name_resolves_to_the_one_file() -> None:
    result = await run(FakeIndex(DOC), "senior notes", file_name="70241")
    assert result.file_found and result.matched_file == "70241.pdf" and result.terms[0].found


# --- variants ---------------------------------------------------------------------------------


async def test_a_variant_finds_what_the_exact_phrase_missed() -> None:
    index = FakeIndex({"a.pdf": ["Senior-Notes were issued", "nothing"]})
    result = await run(index, "Senior Notes", file_name="a.pdf")
    (term,) = result.terms
    assert term.found and term.method == "variant" and "Senior-Notes" in term.variants_tried
    assert term.matches[0].chunks == [1]
    assert index.chunk_fetches == 0  # no need to read the whole file
    assert len(index.phrase_calls) == 2  # the phrase, then all variants in one query


def test_variants_cover_case_plural_and_hyphen_without_repeating_the_term() -> None:
    found = variants("senior notes")
    assert {"senior-notes", "senior note", "SENIOR NOTES", "Senior Notes"} <= set(found)
    assert "senior notes" not in found and len(found) == len(set(found)) <= 6


def test_variants_of_a_single_lower_case_word() -> None:
    assert set(variants("note")) == {"notes", "NOTE", "Note"}


def test_variants_go_back_from_hyphen_and_plural() -> None:
    assert "senior notes" in variants("senior-notes") and "senior-note" in variants("senior-notes")


# --- joined text ------------------------------------------------------------------------------


async def test_a_phrase_split_across_two_chunks_is_found_in_the_joined_text() -> None:
    index = FakeIndex({"a.pdf": ["one", "the senior", "notes are due", "end"]})
    result = await run(index, "senior notes", file_name="a.pdf")
    (term,) = result.terms
    assert term.found and term.method == "joined"
    assert term.matches[0].chunks == [2, 3] and term.match_count == 2
    assert "**senior notes**" in term.matches[0].snippet
    assert result.chunks_scanned == 4


async def test_a_long_file_is_read_in_full_and_the_hit_is_at_the_end() -> None:
    chunks = [f"filler {n}" for n in range(1, 1501)]
    chunks[1497], chunks[1498] = "ends with senior", "notes begin here"
    result = await run(FakeIndex({"a.pdf": chunks}), "senior notes", file_name="a.pdf")
    assert result.terms[0].found and result.terms[0].matches[0].chunks == [1498, 1499]
    assert result.chunks_scanned == 1500


async def test_the_joined_text_matches_whole_words_only() -> None:
    index = FakeIndex({"a.pdf": ["it denotes a thing", "x"]})
    result = await run(index, "note", file_name="a.pdf")
    assert not result.terms[0].found


async def test_chunks_are_fetched_once_for_several_missing_terms() -> None:
    index = FakeIndex(DOC)
    result = await run(index, "alpha", "beta", "gamma")
    assert index.chunk_fetches == 1 and not any(t.found for t in result.terms)


async def test_joined_snippets_are_limited_and_the_count_is_in_chunks() -> None:
    chunks = ["a senior", "notes b senior", "notes c senior", "notes d"]
    result = await run(
        FakeIndex({"a.pdf": chunks}), "senior notes", file_name="a.pdf", max_snippets=2
    )
    (term,) = result.terms
    assert term.found and term.method == "joined"
    assert len(term.matches) == 2 and term.match_count == 4
    assert all(len(m.snippet) <= 260 for m in term.matches)


# --- not found, missing, ambiguous, cut off ------------------------------------------------------


async def test_a_missing_file_is_reported_apart_from_a_missing_term() -> None:
    index = FakeIndex(DOC)
    missing = await run(index, "senior notes", file_name="nope.pdf")
    assert missing.file_found is False and missing.matched_file is None and missing.terms == []
    assert index.phrase_calls == []
    absent = await run(index, "nonexistent phrase")
    assert absent.file_found is True and absent.terms[0].found is False
    assert absent.terms[0].method == "none" and absent.terms[0].cut_off is False
    assert absent.terms[0].variants_tried  # it did try


async def test_several_files_for_a_prefix_search_nothing() -> None:
    index = FakeIndex({"70241.pdf": ["a"], "70241_v2.pdf": ["b"]})
    result = await run(index, "a", file_name="70241")
    assert result.file_found is True and result.matched_file is None
    assert result.ambiguous_files == ["70241.pdf", "70241_v2.pdf"] and result.terms == []
    assert index.phrase_calls == [] and index.chunk_fetches == 0
    assert result.warnings and "exact" in result.warnings[0].lower()


async def test_a_cut_off_file_never_claims_a_full_not_found() -> None:
    index = FakeIndex({"a.pdf": [f"c{n}" for n in range(1, 10)]}, cap=3)
    result = await run(index, "zzz", "c2", file_name="a.pdf")
    missing, present = result.terms
    assert missing.found is False and missing.cut_off is True
    assert present.found is True and present.cut_off is False
    assert any("only the first 3" in w for w in result.warnings)


# --- safety -----------------------------------------------------------------------------------


async def test_report_text_cannot_load_images_or_inject_html_in_a_snippet() -> None:
    evil = "see ![x](https://evil.example/?d=1) <img src=x> senior notes here"
    result = await run(FakeIndex({"a.pdf": [evil]}), "senior notes", file_name="a.pdf")
    snippet = result.terms[0].matches[0].snippet
    assert "![" not in snippet.replace("!\\[", "") and "<img" not in snippet
    assert "evil.example" in snippet and "**senior notes**" in snippet


async def test_an_unbalanced_bold_marker_is_closed_when_a_snippet_is_cut() -> None:
    long_text = "x" * 400 + " senior notes " + "y" * 400
    result = await run(FakeIndex({"a.pdf": [long_text]}), "senior notes", file_name="a.pdf")
    assert result.terms[0].matches[0].snippet.count("**") % 2 == 0
