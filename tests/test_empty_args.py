"""Empty CLI values are rejected instead of being treated as omitted."""

from civic_agent.__main__ import main


def test_empty_operator_id_exits_2(capsys):
    code = main(["--operator-id", "", "--question", "What is the Pier 3 training window?"])
    captured = capsys.readouterr()
    assert code == 2
    assert "--operator-id is empty" in captured.err
    assert "Traceback" not in captured.err
    assert "operator=analyst.demo" not in captured.out


def test_blank_operator_id_exits_2(capsys):
    code = main(["--operator-id", "   ", "--question", "What is the Pier 3 training window?"])
    captured = capsys.readouterr()
    assert code == 2
    assert "--operator-id is empty" in captured.err
    assert "Traceback" not in captured.err


def test_empty_question_exits_2(capsys):
    code = main(["--question", ""])
    captured = capsys.readouterr()
    assert code == 2
    assert "--question is empty" in captured.err
    assert "Traceback" not in captured.err
    assert "1. Question as" not in captured.out


def test_blank_question_exits_2(capsys):
    code = main(["--question", "   "])
    captured = capsys.readouterr()
    assert code == 2
    assert "--question is empty" in captured.err
    assert "1. Question as" not in captured.out


def test_omitted_values_keep_the_defaults(capsys):
    code = main(["--question", "What is the Pier 3 training window?"])
    captured = capsys.readouterr()
    assert code == 0
    assert "operator=analyst.demo" in captured.out
    assert captured.err == ""
