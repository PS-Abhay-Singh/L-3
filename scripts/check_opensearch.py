"""Check the OpenSearch connection for the term check, step by step.

    python scripts/check_opensearch.py                       # connection, login, mapping
    python scripts/check_opensearch.py 70241.pdf "senior notes" "other term"   # and a real check

Only reads. Prints no password and no report text beyond the short snippets of a check.
"""

from __future__ import annotations

import asyncio
import sys
from urllib.parse import quote

import httpx

from rca_agent.config import get_settings
from rca_agent.term_check.checker import check_terms
from rca_agent.term_check.client import OpenSearchClient, TermCheckError, check_url, verify_option
from rca_agent.term_check.diagnose import mapping_problems
from rca_agent.term_check.models import TermCheckRequest


def say(ok: bool, text: str) -> None:
    print(("  OK    " if ok else "  FAIL  ") + text)


def check_mapping() -> bool:
    settings = get_settings()
    assert settings.opensearch_password is not None
    path = f"/{quote(settings.opensearch_index, safe='')}/_mapping"
    try:
        response = httpx.get(  # a read-only GET of the mapping
            settings.opensearch_url.rstrip("/") + path,
            auth=(settings.opensearch_user, settings.opensearch_password.get_secret_value()),
            verify=verify_option(settings),
            timeout=settings.opensearch_timeout_seconds,
        )
    except httpx.TimeoutException:
        say(False, "OpenSearch took too long to answer.")
        return False
    except httpx.HTTPError as exc:
        say(
            False,
            f"Cannot reach OpenSearch ({type(exc).__name__}): check the URL, VPN, certificate.",
        )
        return False
    if response.status_code == 401:
        say(False, "Login rejected: check OPENSEARCH_USER and OPENSEARCH_PASSWORD.")
        return False
    say(True, "Address reachable and login accepted.")
    if response.status_code == 403:
        say(True, "This user may not read the mapping (fine for searching). Skipping field checks.")
        return True
    if response.status_code == 404:
        say(False, f"Index '{settings.opensearch_index}' not found: check OPENSEARCH_INDEX.")
        return False
    if response.status_code >= 400:
        say(False, f"The mapping request returned HTTP {response.status_code}.")
        return False
    problems = mapping_problems(response.json(), settings.opensearch_chunk_field)
    for problem in problems:
        say(False, problem)
    if not problems:
        say(
            True,
            f"Mapping looks right: content (text), file_name.keyword, "
            f"{settings.opensearch_chunk_field} (number).",
        )
    return not problems


async def run_check(file_name: str, terms: list[str]) -> bool:
    settings = get_settings()
    client = OpenSearchClient(settings)
    try:
        result = await check_terms(
            client,
            TermCheckRequest(file_name=file_name, terms=terms),
            max_snippets=settings.opensearch_max_snippets,
        )
    except TermCheckError as exc:
        say(False, str(exc))
        return False
    finally:
        await client.aclose()
    if not result.file_found:
        say(False, f"No file named '{file_name}' in the index.")
        return False
    if result.ambiguous_files:
        say(False, "Several files match: " + ", ".join(result.ambiguous_files))
        return False
    say(True, f"File found: {result.matched_file}")
    for term in result.terms:
        status = "found" if term.found else "NOT found"
        print(f"  - {term.term!r}: {status} ({term.method}), {term.match_count} chunk(s)")
        for match in term.matches:
            print(f"      chunk {match.chunks}: {match.snippet}")
    for warning in result.warnings:
        print(f"  note: {warning}")
    return True


def main() -> int:
    settings = get_settings()
    print("Term check: OpenSearch connection")
    if not (settings.opensearch_url and settings.opensearch_user and settings.opensearch_password):
        say(False, "Set OPENSEARCH_URL, OPENSEARCH_USER and OPENSEARCH_PASSWORD in .env.")
        return 1
    try:
        check_url(settings.opensearch_url)
    except TermCheckError as exc:
        say(False, str(exc))
        return 1
    print(f"  index {settings.opensearch_index} at {httpx.URL(settings.opensearch_url).host}")
    ok = check_mapping()
    if ok and len(sys.argv) >= 3:
        print(f"Checking {sys.argv[1]!r}")
        ok = asyncio.run(run_check(sys.argv[1], sys.argv[2:]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
