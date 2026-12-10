"""A note longer than the tool's limit is rejected, not shortened in silence."""

from types import SimpleNamespace

import pytest

from civic_agent.context import OperatorContext
from civic_agent.retrieval import TRAINING_DOCUMENTS, InputRejected, MissionIndex
from civic_agent.tools import build_tools


def _note_tool():
    tools = build_tools(MissionIndex(TRAINING_DOCUMENTS))
    return next(tool for tool in tools if tool.name == "file_task_note")


def _runtime(log):
    return SimpleNamespace(
        context=OperatorContext(operator_id="op.7", role="operator", task_log=log)
    )


def test_a_note_over_400_characters_is_rejected():
    log: list = []
    with pytest.raises(InputRejected, match="400") as caught:
        _note_tool().func(task_id="TASK-441", note="a" * 401, runtime=_runtime(log))
    assert log == []
    assert "No note was saved" in str(caught.value)


def test_a_note_of_400_characters_is_saved():
    log: list = []
    _note_tool().func(task_id="TASK-441", note="b" * 400, runtime=_runtime(log))
    assert log[0]["note"] == "b" * 400
    assert log[0]["task_id"] == "TASK-441"
