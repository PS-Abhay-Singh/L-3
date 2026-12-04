"""Several files and screenshots for one checklist item."""

from __future__ import annotations

import base64
from typing import Any

import pytest
from pydantic import ValidationError

from rca_agent.agent.evidence import EvidenceChecker
from rca_agent.config import Settings
from rca_agent.llm import ProviderChain, ProviderError
from rca_agent.models import (
    EvidenceCheckRequest,
    EvidenceItem,
    EvidenceNeeded,
    EvidencePart,
    ItemReview,
    LLMEvidenceReview,
    Ticket,
    TicketBrief,
)

TRACES = "Traces for stage sessions 12298 and 12302"
SHOT = "Screenshot of the report library results"
GOOD = (
    "2026-12-01T10:15:30Z INFO checkout started req-123\n"
    "2026-12-01T10:15:31Z ERROR payment gateway timeout req-123"
)
PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * 20).decode()
JPEG = base64.b64encode(b"\xff\xd8\xff" + b"0" * 20).decode()
TICKET = Ticket(key="PAY-1", title="Boom")


def brief(*names: str) -> TicketBrief:
    return TicketBrief(
        problem="p",
        expected_solution="e",
        known_facts=[],
        unknowns=[],
        evidence_needed=[EvidenceNeeded(item=n, why="w", steps=["1"]) for n in names],
    )


def text_part(name: str, content: str) -> EvidencePart:
    return EvidencePart(name=name, content=content)


def image_part(name: str = "shot.png", b64: str = PNG, mime: str = "image/png") -> EvidencePart:
    return EvidencePart(name=name, image_b64=b64, image_mime=mime)


class FakeProvider:
    """Reviews every checklist item as ok and reads every image as `transcript`."""

    def __init__(self, names: list[str], transcript: Any = "Error 500 on /reports") -> None:
        self.name = "openai"
        self.supports_vision = True
        self._names = names
        self._transcript = transcript
        self.prompts: list[str] = []
        self.images_read = 0

    async def parse(self, messages: Any, schema: Any) -> Any:
        self.prompts.append(messages[-1]["content"])
        return LLMEvidenceReview(
            items=[
                ItemReview(checklist_item=n, status="ok", reason="fine", follow_ups=[])
                for n in self._names
            ],
            overall_gaps=[],
        )

    async def read_image(self, image_b64: str, mime: str) -> str:
        self.images_read += 1
        if isinstance(self._transcript, Exception):
            raise self._transcript
        return str(self._transcript)


def checker(settings: Settings, provider: Any) -> EvidenceChecker:
    return EvidenceChecker(settings, chain=ProviderChain([provider]))


async def run(settings: Settings, provider: Any, name: str, item: EvidenceItem, **kw: Any) -> Any:
    request = EvidenceCheckRequest(brief=brief(name), evidence=[item], **kw)
    return await checker(settings, provider).check(TICKET, request)


# --- model validation ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"image_b64": PNG, "image_mime": "image/gif"},  # type not allowed
        {"image_b64": "***not base64***", "image_mime": "image/png"},
        {"image_b64": JPEG, "image_mime": "image/png"},  # bytes do not match the type
        {"image_b64": PNG, "image_mime": None},
        {"image_b64": PNG, "image_mime": "image/png", "content": "also text"},
        {"image_b64": "A" * 6_700_000, "image_mime": "image/png"},  # over 5 MB
    ],
)
def test_bad_image_parts_are_rejected(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        EvidencePart(name="x", **kwargs)


def test_good_images_and_limits() -> None:
    image_part(b64=PNG, mime="image/png")
    image_part(b64=JPEG, mime="image/jpeg")
    with pytest.raises(ValidationError):  # at most 5 images in one check
        EvidenceCheckRequest(
            brief=brief(SHOT),
            evidence=[EvidenceItem(checklist_item=SHOT, parts=[image_part() for _ in range(6)])],
        )
    with pytest.raises(ValidationError):  # item text over 1 MB in total
        EvidenceItem(
            checklist_item=SHOT,
            content="x" * 600_000,
            parts=[text_part("a", "y" * 600_000)],
        )


# --- several text files per item ----------------------------------------------------------


async def test_two_files_are_checked_separately_and_named(dev_settings: Settings) -> None:
    provider = FakeProvider([TRACES])
    item = EvidenceItem(
        checklist_item=TRACES, parts=[text_part("a.log", GOOD), text_part("b.log", GOOD)]
    )
    result = await run(dev_settings, provider, TRACES, item, example_id="req-123")
    verdict = result.items[0]
    assert verdict.status == "ok"
    assert any(f.startswith("a.log:") for f in verdict.findings)
    assert any(f.startswith("b.log:") for f in verdict.findings)


async def test_one_empty_file_makes_the_item_need_more_and_names_it(
    dev_settings: Settings,
) -> None:
    item = EvidenceItem(
        checklist_item=TRACES, parts=[text_part("a.log", GOOD), text_part("b.log", "  \n")]
    )
    result = await run(dev_settings, FakeProvider([TRACES]), TRACES, item, example_id="req-123")
    verdict = result.items[0]
    assert verdict.status == "needs_more"
    assert any("b.log" in p and "empty" in p for p in verdict.problems)


async def test_pasted_text_and_files_are_all_included(dev_settings: Settings) -> None:
    provider = FakeProvider([TRACES])
    item = EvidenceItem(
        checklist_item=TRACES, content=GOOD, parts=[text_part("a.log", GOOD + "\nfrom-file-a")]
    )
    await run(dev_settings, provider, TRACES, item, example_id="req-123")
    assert "--- pasted text ---" in provider.prompts[0]
    assert "--- file: a.log ---" in provider.prompts[0]
    assert "from-file-a" in provider.prompts[0]


async def test_each_file_gets_a_fair_share_of_the_size_budget(dev_settings: Settings) -> None:
    small = dev_settings.model_copy(update={"max_evidence_chars": 600})
    provider = FakeProvider([TRACES])
    a = "AAA-START req-123\n" + "x" * 5000 + "\nAAA-END"
    b = "BBB-START req-123\n" + "y" * 5000 + "\nBBB-END"
    item = EvidenceItem(checklist_item=TRACES, parts=[text_part("a.log", a), text_part("b.log", b)])
    await run(small, provider, TRACES, item)
    prompt = provider.prompts[0]
    assert "AAA-START" in prompt and "BBB-START" in prompt
    assert "AAA-END" in prompt and "BBB-END" in prompt


async def test_secrets_in_any_file_are_masked(dev_settings: Settings) -> None:
    provider = FakeProvider([TRACES])
    secret = "password=hunter2-SECRET"
    item = EvidenceItem(
        checklist_item=TRACES, parts=[text_part("a.log", GOOD), text_part("b.log", GOOD + secret)]
    )
    result = await run(dev_settings, provider, TRACES, item, example_id="req-123")
    assert "hunter2-SECRET" not in provider.prompts[0]
    assert result.redactions >= 1


# --- screenshots --------------------------------------------------------------------------


async def test_image_is_read_then_reviewed_like_text(dev_settings: Settings) -> None:
    provider = FakeProvider([SHOT])
    item = EvidenceItem(checklist_item=SHOT, parts=[image_part()])
    # example_id is not in the transcript: the log rules must not apply to images
    result = await run(dev_settings, provider, SHOT, item, example_id="req-999")
    verdict = result.items[0]
    assert verdict.status == "ok" and verdict.detected_format == "image"
    assert any("image" in f.lower() and "imperfect" in f.lower() for f in verdict.findings)
    assert "--- image: shot.png ---" in provider.prompts[0]
    assert "Error 500 on /reports" in provider.prompts[0]
    assert result.vision_llm is not None and result.vision_llm.provider == "openai"
    assert provider.images_read == 1


async def test_secret_in_a_transcript_is_masked_before_review(dev_settings: Settings) -> None:
    provider = FakeProvider([SHOT], transcript="Authorization: Bearer abc123SECRETtoken456")
    item = EvidenceItem(checklist_item=SHOT, parts=[image_part()])
    result = await run(dev_settings, provider, SHOT, item)
    assert "abc123SECRETtoken456" not in provider.prompts[0]
    assert result.redactions >= 1


async def test_unreadable_image_needs_more_and_does_not_fail_the_check(
    dev_settings: Settings,
) -> None:
    provider = FakeProvider([SHOT], transcript=ProviderError("rate limit"))
    item = EvidenceItem(checklist_item=SHOT, parts=[image_part()])
    result = await run(dev_settings, provider, SHOT, item)
    verdict = result.items[0]
    assert verdict.status == "needs_more"
    assert any("shot.png" in p and "rate limit" in p for p in verdict.problems)
    assert result.ready_for_rca is False


async def test_no_vision_provider_says_how_to_enable_it(dev_settings: Settings) -> None:
    provider = FakeProvider([SHOT])
    provider.supports_vision = False
    item = EvidenceItem(checklist_item=SHOT, parts=[image_part()])
    result = await run(dev_settings, provider, SHOT, item)
    assert result.items[0].status == "needs_more"
    assert any("NVIDIA_VISION_MODEL" in p for p in result.items[0].problems)


async def test_blank_transcript_is_not_evidence(dev_settings: Settings) -> None:
    item = EvidenceItem(checklist_item=SHOT, parts=[image_part()])
    result = await run(dev_settings, FakeProvider([SHOT], transcript="  "), SHOT, item)
    assert result.items[0].status == "needs_more"


async def test_skipped_item_does_not_read_its_images(dev_settings: Settings) -> None:
    provider = FakeProvider([SHOT])
    item = EvidenceItem(checklist_item=SHOT, skipped=True, parts=[image_part()])
    result = await run(dev_settings, provider, SHOT, item)
    assert result.items[0].status == "skipped" and provider.images_read == 0


async def test_text_and_image_in_one_item(dev_settings: Settings) -> None:
    provider = FakeProvider([TRACES])
    item = EvidenceItem(
        checklist_item=TRACES, parts=[text_part("a.log", GOOD), image_part("shot.png")]
    )
    result = await run(dev_settings, provider, TRACES, item, example_id="req-123")
    verdict = result.items[0]
    assert verdict.status == "ok"
    assert "image" in verdict.detected_format
