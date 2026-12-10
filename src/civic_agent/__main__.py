"""Run the study agent from the command line.

Examples:
    python -m civic_agent
    python -m civic_agent --role viewer
    python -m civic_agent --role operator --approve
    python -m civic_agent --live --question "What is the Pier 3 training window?"

The default process never contacts a model provider. `--live` does, and it
sends the system prompt, the tool schemas, and the retrieved excerpts to
OpenAI. Keep real mission data out of this lab.
"""

import argparse
import importlib.metadata
import json
import os
import sys
from functools import wraps

from civic_agent.context import OperatorContext
from civic_agent.harness import build_study_agent, resume_turn, run_turn
from civic_agent.settings import load_settings


def _program_name() -> str:
    """The name help should show.

    A console-script launch already has that name in argv. `python -m`
    leaves `__main__.py` there, so use the script name from pyproject.
    """

    invoked = os.path.basename(sys.argv[0])
    if invoked in {"", "__main__.py"}:
        return "civic-agent"
    return invoked


def _version_text() -> str:
    try:
        version = importlib.metadata.version("civic-agent")
    except importlib.metadata.PackageNotFoundError:
        version = "0.1.0"
    return f"{_program_name()} {version}"


def _args_for_display(args) -> str:
    """Show tool arguments, with note text replaced.

    The demo already says the audit omits note text. The transcript has to
    do the same, or the note is still on stdout. The user's own message
    is printed separately and is not passed through here.
    """

    shown = dict(args or {})
    if "note" in shown:
        shown["note"] = "[redacted]"
    return json.dumps(shown, sort_keys=True)


def _is_auth_failure(exc: BaseException) -> bool:
    """True when OpenAI rejected the key, including when a wrapper hides it."""

    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        rejected = getattr(current, "status_code", None) == 401
        if rejected or type(current).__name__ == "AuthenticationError":
            return True
        if current.__cause__ is not None:
            current = current.__cause__
        elif not current.__suppress_context__:
            current = current.__context__
        else:
            current = None
    return False


def _report_auth_failure(fn):
    """Turn a rejected API key into a one-line error instead of a traceback."""

    @wraps(fn)
    def wrapped(argv: list[str] | None = None) -> int:
        try:
            return fn(argv)
        except Exception as exc:
            if _is_auth_failure(exc):
                print("error: OpenAI rejected the API key.", file=sys.stderr)
                return 2
            raise

    return wrapped


def format_transcript(messages) -> str:
    lines = []
    for message in messages:
        kind = message.type
        if kind == "system":
            continue
        if kind == "human":
            lines.append(f"You: {message.content}")
        elif kind == "ai":
            for call in getattr(message, "tool_calls", None) or []:
                lines.append(f"Model calls {call['name']} {_args_for_display(call['args'])}")
            if message.content:
                lines.append(f"Agent: {message.content}")
        elif kind == "tool":
            lines.append(f"Tool result:\n{message.content}")
    return "\n".join(lines)


def _print_pause(turn, will_resume: bool) -> None:
    print("Paused. A write is waiting for a person.")
    for action in turn.pending:
        print(f"  tool: {action['name']}")
        print(f"  args: {_args_for_display(action.get('args', {}))}")
    if not will_resume:
        print(
            "Stopped before the write. --approve and --reject apply only in this same process. "
            "A later command starts a new demo and does not resume this one."
        )


def _finish_if_needed(bundle, context, thread_id, turn, decision: str | None):
    if not turn.paused:
        return turn
    _print_pause(turn, will_resume=decision is not None)
    if decision is None:
        return turn
    decisions = [{"type": "approve"}] if decision == "approve" else [
        {"type": "reject", "message": "Leave the task log unchanged."}
    ]
    print(f"Resuming with {decision}.")
    return resume_turn(bundle, context, thread_id, decisions)


@_report_auth_failure
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=_program_name(),
        description="Run the Civic Agent study agent.",
    )
    parser.add_argument("--version", action="version", version=_version_text())
    parser.add_argument("--live", action="store_true", help="Call OpenAI. Off by default.")
    parser.add_argument("--role", default="analyst", choices=["viewer", "analyst", "operator"])
    parser.add_argument("--operator-id", default=None)
    parser.add_argument("--question", default=None, help="Ask one question instead of the guided demo.")
    parser.add_argument(
        "--thread",
        default="demo",
        help=(
            "Conversation id for this run. A paused demo does not survive the process, "
            "so reusing an id starts a new demo."
        ),
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--approve", action="store_true", help="Approve a paused write.")
    group.add_argument("--reject", action="store_true", help="Reject a paused write.")
    args = parser.parse_args(argv)
    if args.operator_id is not None and not args.operator_id.strip():
        print("error: --operator-id is empty.", file=sys.stderr)
        return 2
    if args.question is not None and not args.question.strip():
        print("error: --question is empty.", file=sys.stderr)
        return 2

    operator_id = args.operator_id or f"{args.role}.demo"
    try:
        settings = load_settings(live=args.live, role=args.role, operator_id=operator_id)
    except (ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(settings.describe())
    print("Records: fictional, UNCLASSIFIED//TRAINING ONLY.")
    bundle = build_study_agent(settings)
    decision = "approve" if args.approve else "reject" if args.reject else None

    if args.question:
        context = OperatorContext(operator_id=settings.operator_id, role=settings.role, task_log=[])
        turn = run_turn(bundle, args.question, context, args.thread)
        turn = _finish_if_needed(bundle, context, args.thread, turn, decision)
        print()
        print(format_transcript(turn.messages))
        return 0

    # One compiled graph, two roles. The role is on the context of each
    # call, so the same agent can serve a reader and a writer.
    print()
    print(f"1. Question as {settings.role}. Thread '{args.thread}-question'.")
    reader = OperatorContext(operator_id=settings.operator_id, role=settings.role, task_log=[])
    question_thread = f"{args.thread}-question"
    first = run_turn(
        bundle,
        "What is the Pier 3 training window, and is there camera follow-up?",
        reader,
        question_thread,
    )
    print(format_transcript(first.messages))
    print()
    print("Follow-up on the same thread. The earlier turn is still in the checkpointer.")
    print("The study model searches again. A live model can reuse the earlier tool results.")
    second = run_turn(bundle, "What time does that window end?", reader, question_thread)
    print(format_transcript(second.messages[len(first.messages) :]))
    state = bundle.graph.get_state({"configurable": {"thread_id": question_thread}})
    human_turns = [message.content for message in state.values["messages"] if message.type == "human"]
    print(f"Thread now holds {len(human_turns)} user turns.")

    print()
    print(
        f"2. Write as {settings.role}. Thread '{args.thread}-note'. "
        "The tool pauses before it saves anything."
    )
    notes: list = []
    operator = OperatorContext(
        operator_id=settings.operator_id,
        role=settings.role,
        task_log=notes,
    )
    note_thread = f"{args.thread}-note"
    paused = run_turn(
        bundle,
        "Record a note on TASK-441 that the camera recheck is scheduled.",
        operator,
        note_thread,
    )
    finished = _finish_if_needed(bundle, operator, note_thread, paused, decision)
    print(format_transcript(finished.messages))
    print(f"Task log entries: {len(notes)}")
    print()
    print("Audit (tool name, status, argument names, operator). Note text is not stored here.")
    for event in bundle.audit:
        print(f"  {event}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
