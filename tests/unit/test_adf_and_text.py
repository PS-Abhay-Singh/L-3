from rca_agent.integrations.jira import adf_to_text
from rca_agent.textutil import trim_middle


def test_adf_paragraphs_lists_code_and_mentions() -> None:
    doc = {
        "type": "doc",
        "content": [
            {
                "type": "paragraph",
                "content": [
                    {"type": "text", "text": "Hi "},
                    {"type": "mention", "attrs": {"text": "@Sam"}},
                ],
            },
            {
                "type": "bulletList",
                "content": [
                    {
                        "type": "listItem",
                        "content": [
                            {"type": "paragraph", "content": [{"type": "text", "text": "one"}]}
                        ],
                    },
                    {
                        "type": "listItem",
                        "content": [
                            {"type": "paragraph", "content": [{"type": "text", "text": "two"}]}
                        ],
                    },
                ],
            },
            {"type": "codeBlock", "content": [{"type": "text", "text": "ERROR 500"}]},
        ],
    }
    text = adf_to_text(doc)
    assert "Hi @Sam" in text
    assert "- one" in text and "- two" in text
    assert "```\nERROR 500\n```" in text


def test_adf_handles_none_and_plain_string() -> None:
    assert adf_to_text(None) == ""
    assert adf_to_text("already text") == "already text"


def test_trim_middle_keeps_head_and_tail() -> None:
    text = "A" * 100 + "B" * 100 + "C" * 100
    out = trim_middle(text, 120)
    assert len(out) <= 120
    assert out.startswith("A") and out.endswith("C")
    assert "[... trimmed ...]" in out


def test_trim_middle_leaves_short_text() -> None:
    assert trim_middle("short", 100) == "short"
