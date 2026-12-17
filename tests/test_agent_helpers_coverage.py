"""Tests for previously uncovered agent helper functions."""
from __future__ import annotations

import pytest

from arc_llama.agent.prompts import format_tool_result
from arc_llama.agent.questions import format_answers
from arc_llama.agent.responses import ModelResponseError, completion_message


def test_format_answers_handles_dismissed_and_multiple_questions() -> None:
    questions = [
        {"question": "Pick a backend"},
        {"question": "Pick a quant"},
        {"question": "Extra question"},
    ]
    assert (
        format_answers(questions, None)
        == "The user dismissed the question without answering. Continue with your best judgement or stop and explain."
    )

    formatted = format_answers(questions, [["SYCL", "Vulkan"], []])
    assert formatted == (
        "The user answered:\n\n"
        "Pick a backend\nAnswer: SYCL, Vulkan\n\n"
        "Pick a quant\nAnswer: (no answer)\n\n"
        "Extra question\nAnswer: (no answer)"
    )


@pytest.mark.parametrize(
    ("error", "expected_status"),
    [(False, "ok"), (True, "error")],
)
def test_format_tool_result_wraps_output_with_status(error: bool, expected_status: str) -> None:
    out = format_tool_result("read_file", {"path": "README.md"}, "file contents", error=error)
    assert out == f'<tool_result name="read_file" status="{expected_status}">\nfile contents\n</tool_result>'


def test_completion_message_normalizes_missing_and_colliding_call_ids() -> None:
    payload = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": None,
                    "tool_calls": [
                        {"function": {"name": "first", "arguments": "{}"}},
                        {"id": "call-0", "function": {"name": "second", "arguments": {"x": 1}}},
                        {"function": {"name": "third", "arguments": "{}"}},
                    ],
                },
            }
        ]
    }
    choice, message = completion_message(payload)
    assert choice["finish_reason"] == "tool_calls"
    assert message["role"] == "assistant"
    assert [c["id"] for c in message["tool_calls"]] == ["call-0-generated", "call-0", "call-2"]


def test_completion_message_rejects_invalid_and_error_responses() -> None:
    with pytest.raises(ModelResponseError, match="error response"):
        completion_message({"error": {"message": "bad"}})

    with pytest.raises(ModelResponseError, match="declined"):
        completion_message({"choices": [{"message": {"refusal": "nope"}}]})

    with pytest.raises(ModelResponseError, match="choices"):
        completion_message({"choices": []})

    with pytest.raises(ModelResponseError, match="unique nonempty string"):
        completion_message(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"id": "dup", "function": {"name": "a", "arguments": "{}"}},
                                {"id": "dup", "function": {"name": "b", "arguments": "{}"}},
                            ]
                        }
                    }
                ]
            }
        )
