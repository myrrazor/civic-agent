"""A brief may cite only source ids the search tools already returned."""

from types import SimpleNamespace

import pytest

from civic_agent.context import OperatorContext
from civic_agent.retrieval import TRAINING_DOCUMENTS, InputRejected, MissionIndex
from civic_agent.tools import build_tools


def _tools():
    index = MissionIndex(TRAINING_DOCUMENTS)
    return {tool.name: tool for tool in build_tools(index)}


def _runtime(role: str, thread_id: str):
    return SimpleNamespace(
        context=OperatorContext(operator_id=f"{role}.1", role=role, task_log=[]),
        config={"configurable": {"thread_id": thread_id}},
    )


def _brief(citations):
    return {
        "answer": "The window is 06:00 to 10:00.",
        "citations": citations,
        "confidence": "high",
        "gaps": "",
    }


def test_brief_rejects_citations_that_were_not_retrieved():
    tools = _tools()
    runtime = _runtime("analyst", "one-thread")
    tools["search_training_reports"].func(
        query="Pier 3 training window",
        limit=3,
        runtime=runtime,
    )

    with pytest.raises(InputRejected, match="DOC-DOES-NOT-EXIST"):
        tools["submit_mission_brief"].func(**_brief(["DOC-DOES-NOT-EXIST"]), runtime=runtime)
    with pytest.raises(InputRejected, match="TASK-441"):
        tools["submit_mission_brief"].func(**_brief(["TASK-441"]), runtime=runtime)


def test_brief_accepts_a_retrieved_id_and_an_empty_list():
    tools = _tools()
    runtime = _runtime("analyst", "one-thread")
    tools["search_training_reports"].func(
        query="Pier 3 training window",
        limit=3,
        runtime=runtime,
    )

    cited = tools["submit_mission_brief"].func(**_brief(["DOC-PIER-14"]), runtime=runtime)
    assert "DOC-PIER-14" in cited

    empty = tools["submit_mission_brief"].func(**_brief([]), runtime=runtime)
    assert '"citations":[]' in empty or '"citations": []' in empty


def test_an_id_retrieved_on_another_thread_is_rejected():
    tools = _tools()
    analyst = _runtime("analyst", "thread-a")
    tools["search_task_log"].func(query="recheck Pier 3 cameras", limit=3, runtime=analyst)

    other_thread = _runtime("analyst", "other-thread")
    with pytest.raises(InputRejected, match="TASK-441"):
        tools["submit_mission_brief"].func(**_brief(["TASK-441"]), runtime=other_thread)


def test_an_id_retrieved_by_another_role_on_the_same_thread_is_rejected():
    tools = _tools()
    analyst = _runtime("analyst", "thread-a")
    tools["search_task_log"].func(query="recheck Pier 3 cameras", limit=3, runtime=analyst)

    viewer = _runtime("viewer", "thread-a")
    with pytest.raises(InputRejected, match="TASK-441"):
        tools["submit_mission_brief"].func(**_brief(["TASK-441"]), runtime=viewer)
