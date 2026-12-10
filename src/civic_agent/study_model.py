"""A chat model that does not call a provider.

`create_agent` does not care whether the model is OpenAI or this class. It
needs something that implements the chat-model interface:

- `bind_tools` receives the tools for this step and returns a model that
  knows those names. Middleware may bind a shorter list than the full set,
  which is how a viewer loses the task-log tool.
- `_generate` reads the messages so far and returns the next `AIMessage`.
  An `AIMessage` with `tool_calls` asks the harness to run those tools.
  An `AIMessage` with plain content ends the loop, unless a tool was
  marked `return_direct`.

The rules below are deliberately simple so you can predict the trace.
A live model makes this choice itself from the system prompt and the tool
descriptions. Swap this class for `openai:<model>` in `harness.py` when
you want that.
"""

import re
import uuid
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

_NOTE_PHRASES = (
    "file a note",
    "record a note",
    "add a note",
    "file a task",
    "record a task",
)
# Any task-shaped token, not only TASK- and digits. A token that is not a
# real task is passed through so the tool can reject it instead of this
# model quietly substituting TASK-441.
_TASK_TOKEN = re.compile(r"\bTASK-[A-Za-z0-9]+\b", re.IGNORECASE)
_SOURCE_ID = re.compile(r"^source_id: (\S+)", re.MULTILINE)
_EXCERPT = re.compile(r"^excerpt: (.*)$", re.MULTILINE)


def _last_human(messages: list[BaseMessage]) -> str:
    text = ""
    for message in messages:
        if message.type == "human":
            text = str(message.content)
    return text


def _since_last_human(messages: list[BaseMessage]) -> list[BaseMessage]:
    last = -1
    for index, message in enumerate(messages):
        if message.type == "human":
            last = index
    return list(messages[last + 1 :])


class ScriptedStudyModel(BaseChatModel):
    """Predictable stand-in used by the tests and by the default CLI."""

    tool_names: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "civic-agent-study"

    def bind_tools(self, tools, **kwargs: Any):
        names = []
        for item in tools:
            if isinstance(item, dict):
                names.append(str(item.get("name", "")))
            else:
                names.append(str(getattr(item, "name", "")))
        return self.model_copy(update={"tool_names": names})

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        user = _last_human(messages)
        recent = _since_last_human(messages)
        called = [call["name"] for message in recent for call in (getattr(message, "tool_calls", None) or [])]
        available = set(self.tool_names)
        tool_messages = [message for message in recent if message.type == "tool"]

        # A write is a different path from a question. Do it only when the
        # person asked, and only when this role can see the tool.
        if _wants_note(user) and "file_task_note" in available:
            if "file_task_note" not in called:
                return _result(_call("file_task_note", {"task_id": _task_id(user), "note": user.strip()}))
            return _result(_note_brief(tool_messages))

        # Read every source this role is allowed to read, one tool at a time.
        # A live model would pick. The script makes the trace easy to follow.
        if "search_training_reports" in available and "search_training_reports" not in called:
            return _result(_call("search_training_reports", {"query": user}))
        if "search_task_log" in available and "search_task_log" not in called:
            return _result(_call("search_task_log", {"query": user}))
        if "submit_mission_brief" in available and "submit_mission_brief" not in called:
            return _result(_research_brief(user, available, tool_messages))
        return _result(AIMessage(content="I have nothing else to add."))


def _wants_note(text: str) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in _NOTE_PHRASES)


def _task_id(text: str) -> str:
    """Use the id the person wrote.

    TASK-441 is only the stand-in when the request names no task id at all.
    """

    match = _TASK_TOKEN.search(text)
    return match.group(0) if match else "TASK-441"


def _call(name: str, args: dict) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": args,
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "tool_call",
            }
        ],
    )


def _result(message: AIMessage) -> ChatResult:
    return ChatResult(generations=[ChatGeneration(message=message)])


def _note_brief(tool_messages: list[BaseMessage]) -> AIMessage:
    texts = [str(message.content) for message in tool_messages]
    if any(text.startswith("Recorded a note") for text in texts):
        answer = "The note was recorded."
        confidence = "medium"
        gaps = ""
    else:
        answer = "The note was not recorded."
        confidence = "low"
        # A tool error is the tool refusing the write. A rejection from the
        # reviewer never reaches the tool, so it has no "Tool error" line.
        tool_error = next((text for text in texts if text.startswith("Tool error:")), "")
        gaps = tool_error.removeprefix("Tool error: ").strip() or "The reviewer did not approve the write."
    return _call(
        "submit_mission_brief",
        {"answer": answer, "citations": [], "confidence": confidence, "gaps": gaps},
    )


def _research_brief(user: str, available: set[str], tool_messages: list[BaseMessage]) -> AIMessage:
    citations: list[str] = []
    excerpts: list[str] = []
    for message in tool_messages:
        text = str(message.content)
        for source_id in _SOURCE_ID.findall(text):
            if source_id not in citations:
                citations.append(source_id)
        excerpts.extend(_EXCERPT.findall(text))

    gaps: list[str] = []
    # "camera" and "follow-up" are in the tabletop question a viewer is
    # asked. If that role cannot open the task log, the brief has to say
    # so instead of pretending the reports were the whole story.
    needs_task_log = any(word in user.lower() for word in ("task", "camera", "follow-up", "follow up"))
    if needs_task_log and "search_task_log" not in available:
        gaps.append("The task log is not available to this role.")
    if _wants_note(user) and "file_task_note" not in available:
        gaps.append("This role cannot record notes.")

    if excerpts:
        answer = " ".join(excerpt.strip() for excerpt in excerpts if excerpt.strip())
    else:
        answer = "I could not find a training record that answers this."

    if citations and not gaps:
        confidence = "high"
    elif citations:
        confidence = "medium"
    else:
        confidence = "low"

    return _call(
        "submit_mission_brief",
        {
            "answer": answer,
            "citations": citations,
            "confidence": confidence,
            "gaps": " ".join(gaps),
        },
    )
