"""The pause message must not claim a later command can resume it."""

from types import SimpleNamespace

import pytest

from civic_agent.__main__ import _print_pause, main


def test_pause_message_does_not_promise_a_later_command(capsys):
    turn = SimpleNamespace(
        pending=[{"name": "file_task_note", "args": {"task_id": "TASK-441", "note": "kept"}}]
    )
    _print_pause(turn, will_resume=False)
    text = capsys.readouterr().out
    assert "Pass --approve or --reject to continue." not in text
    assert "same process" in text
    assert "does not resume" in text


def test_thread_help_does_not_say_continue(capsys):
    with pytest.raises(SystemExit) as caught:
        main(["--help"])
    assert caught.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "continue" not in text
    assert "starts a new demo" in text
