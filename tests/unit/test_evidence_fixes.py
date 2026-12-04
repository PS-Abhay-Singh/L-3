"""Regression tests for the review of the multi-file / screenshot feature."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from test_evidence_parts import (
    GOOD,
    FakeProvider,
    image_part,
    run,
    text_part,
)

from rca_agent.agent.evidence import _allocate
from rca_agent.config import Settings
from rca_agent.llm.errors import ModelRefusal
from rca_agent.llm.providers import NvidiaProvider, OpenAIProvider
from rca_agent.models import EvidenceItem

GATEWAY = "API gateway logs"
OTHER = "2026-12-01T10:15:30Z INFO unrelated service started ok\n2026-12-01T10:15:31Z ERROR boom 77"


# I1: the example id is one check for the whole item, not one per file


async def test_example_id_in_any_file_is_enough(dev_settings: Settings) -> None:
    item = EvidenceItem(
        checklist_item=GATEWAY, parts=[text_part("a.log", GOOD), text_part("b.log", OTHER)]
    )
    result = await run(dev_settings, FakeProvider([GATEWAY]), GATEWAY, item, example_id="req-123")
    verdict = result.items[0]
    assert verdict.status == "ok", verdict.problems
    assert any("req-123" in f and "appears" in f for f in verdict.findings)


async def test_example_id_missing_everywhere_is_reported_once(dev_settings: Settings) -> None:
    item = EvidenceItem(
        checklist_item=GATEWAY, parts=[text_part("a.log", OTHER), text_part("b.log", OTHER)]
    )
    result = await run(dev_settings, FakeProvider([GATEWAY]), GATEWAY, item, example_id="req-123")
    verdict = result.items[0]
    assert verdict.status == "needs_more"
    assert sum("req-123" in p for p in verdict.problems) == 1


# I2: a short pasted note next to good files is context, not evidence to fail


@pytest.mark.parametrize("note", ["see attached", "2026-12-01T10:15:30Z the failing call"])
async def test_a_pasted_note_next_to_files_does_not_fail_the_item(
    dev_settings: Settings, note: str
) -> None:
    item = EvidenceItem(checklist_item=GATEWAY, content=note, parts=[text_part("a.log", GOOD)])
    result = await run(dev_settings, FakeProvider([GATEWAY]), GATEWAY, item, example_id="req-123")
    assert result.items[0].status == "ok", result.items[0].problems


async def test_a_pasted_note_is_still_sent_to_the_review(dev_settings: Settings) -> None:
    provider = FakeProvider([GATEWAY])
    item = EvidenceItem(
        checklist_item=GATEWAY, content="see attached", parts=[text_part("a.log", GOOD)]
    )
    await run(dev_settings, provider, GATEWAY, item, example_id="req-123")
    assert "see attached" in provider.prompts[0]


# I3: a refusal to read a screenshot is an answer: never sent on to another provider


def _refusal_reply() -> Any:
    message = SimpleNamespace(content=None, refusal="I can't help with that")
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class _Completions:
    async def create(self, **kwargs: Any) -> Any:
        return _refusal_reply()


def _client() -> Any:
    return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))


async def test_image_refusal_raises_model_refusal_for_both_providers() -> None:
    with pytest.raises(ModelRefusal):
        await OpenAIProvider(model="m", client=_client()).read_image("aGk=", "image/png")
    with pytest.raises(ModelRefusal):
        await NvidiaProvider(model="m", vision_model="v", client=_client()).read_image(
            "aGk=", "image/png"
        )


async def test_refused_image_needs_more_and_says_so(dev_settings: Settings) -> None:
    provider = FakeProvider(["Shot"], transcript=ModelRefusal("Model refused: no"))
    item = EvidenceItem(checklist_item="Shot", parts=[image_part()])
    result = await run(dev_settings, provider, "Shot", item)
    assert result.items[0].status == "needs_more"
    assert any("refused" in p for p in result.items[0].problems)


# I5: share the size budget by need, not equally


def test_allocate_gives_small_parts_their_full_size() -> None:
    assert _allocate([20, 50_000], 8000) == [20, 7980]
    assert _allocate([50_000, 50_000], 8000) == [4000, 4000]
    assert _allocate([100, 200, 50_000], 1000) == [100, 200, 700]
    assert _allocate([10, 10], 8000) == [10, 10]
    assert _allocate([], 100) == []


async def test_a_big_log_next_to_a_small_note_keeps_most_of_the_budget(
    dev_settings: Settings,
) -> None:
    provider = FakeProvider([GATEWAY])
    big = "START req-123\n" + "x" * 50_000 + "\nEND"
    item = EvidenceItem(
        checklist_item=GATEWAY, content="see attached", parts=[text_part("a.log", big)]
    )
    await run(dev_settings, provider, GATEWAY, item, example_id="req-123")
    assert provider.prompts[0].count("x") > 7000
