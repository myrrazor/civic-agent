"""The demo prints that a note was proposed, not the note text."""

from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage

from civic_agent.__main__ import _print_pause, format_transcript


def test_transcript_redacts_note_arguments_and_keeps_the_user_message():
    note = "the camera recheck is scheduled"
    messages = [
        HumanMessage(f"Record a note on TASK-441 that {note}."),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "file_task_note",
                    "args": {"note": note, "task_id": "TASK-441"},
                    "id": "call-1",
                    "type": "tool_call",
                }
            ],
        ),
    ]
    text = format_transcript(messages)
    assert f"You: Record a note on TASK-441 that {note}." in text
    assert '"note": "[redacted]"' in text
    assert text.count(note) == 1


def test_pause_redacts_the_note_argument(capsys):
    _print_pause(
        SimpleNamespace(
            pending=[
                {
                    "name": "file_task_note",
                    "args": {"note": "secret note text", "task_id": "TASK-441"},
                }
            ]
        ),
        will_resume=True,
    )
    text = capsys.readouterr().out
    assert "secret note text" not in text
    assert "[redacted]" in text
    assert "TASK-441" in text
