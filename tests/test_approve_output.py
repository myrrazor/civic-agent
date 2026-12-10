"""--approve should print the note conversation once."""

from civic_agent.__main__ import main


def test_approve_prints_the_note_conversation_once(capsys):
    code = main(["--role", "operator", "--approve"])
    text = capsys.readouterr().out
    assert code == 0
    assert "Task log entries: 1" in text
    assert text.count("You: Record a note on TASK-441") == 1
    assert text.count("Model calls file_task_note") == 1
