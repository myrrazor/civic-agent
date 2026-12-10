"""Tool limits that the agent tests did not pin."""

from types import SimpleNamespace

import pytest

from civic_agent.context import OperatorContext
from civic_agent.retrieval import (
    TRAINING_DOCUMENTS,
    Document,
    InputRejected,
    MissionIndex,
)
from civic_agent.tools import build_tools


def _note_tool():
    tools = build_tools(MissionIndex(TRAINING_DOCUMENTS))
    return next(tool for tool in tools if tool.name == "file_task_note")


def _runtime(log):
    return SimpleNamespace(
        context=OperatorContext(operator_id="op.7", role="operator", task_log=log)
    )


def test_bad_task_id_is_rejected_and_not_saved():
    log: list = []
    with pytest.raises(InputRejected, match="Unknown task_id"):
        _note_tool().func(task_id="TASK-NOPE", note="Camera recheck is scheduled.", runtime=_runtime(log))
    assert log == []


def test_empty_note_is_rejected():
    log: list = []
    with pytest.raises(InputRejected, match="Note is empty"):
        _note_tool().func(task_id="TASK-441", note="   ", runtime=_runtime(log))
    assert log == []


def test_search_returns_at_most_three_hits():
    docs = tuple(
        Document(
            source_id=f"DOC-{index}",
            title=f"note {index}",
            collection="reports",
            text="pier window training tabletop",
        )
        for index in range(5)
    )
    index = MissionIndex(docs)
    assert len(index.search("pier window training", collection="reports", limit=10)) == 3
    assert len(index.search("pier window training", collection="reports", limit=2)) == 2
