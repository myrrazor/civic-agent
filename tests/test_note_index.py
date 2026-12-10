"""Saved notes stay on the task log. search_task_log does not index them."""

from types import SimpleNamespace

from civic_agent.context import OperatorContext
from civic_agent.retrieval import TRAINING_DOCUMENTS, MissionIndex
from civic_agent.tools import build_tools


def test_saved_note_is_not_in_search_task_log():
    tools = {tool.name: tool for tool in build_tools(MissionIndex(TRAINING_DOCUMENTS))}
    log: list = []
    runtime = SimpleNamespace(
        context=OperatorContext(operator_id="op.7", role="operator", task_log=log)
    )
    tools["file_task_note"].func(
        task_id="TASK-441",
        note="The camera recheck is scheduled for Thursday.",
        runtime=runtime,
    )

    found = tools["search_task_log"].func(
        query="recheck cameras Thursday",
        limit=3,
        runtime=runtime,
    )
    assert len(log) == 1
    assert "Thursday" not in found
    assert "TASK-441" in found
