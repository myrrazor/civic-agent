"""The demo write uses the role and operator id from the command line."""

from civic_agent.__main__ import main


def test_the_write_uses_the_requested_operator(capsys):
    code = main(["--role", "operator", "--operator-id", "desk.4", "--approve"])
    text = capsys.readouterr().out
    assert code == 0
    assert "role=operator" in text
    assert "Task log entries: 1" in text
    assert "desk.4" in text
    assert "op.demo" not in text


def test_a_viewer_demo_does_not_save_a_note(capsys):
    code = main(["--role", "viewer", "--operator-id", "viewer.9", "--approve"])
    text = capsys.readouterr().out
    assert code == 0
    assert "role=viewer" in text
    assert "Task log entries: 0" in text
    assert "cannot record notes" in text
    assert "op.demo" not in text
