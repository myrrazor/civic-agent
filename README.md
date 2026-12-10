# Civic Agent

A small Python agent you can run, test, and read. It is a study sketch of the pieces that show up when you build an agent for a government customer: a model loop, tools, retrieval with citations, role limits, a person approving writes, and an audit trail.

The records it searches are fictional and marked `UNCLASSIFIED//TRAINING ONLY`. Do not put real mission data in it.

Tested with LangChain 1.5.2, LangGraph 1.2.25, and Python 3.12. `uv.lock` pins that set. The default run does not call OpenAI.

## Run it

On a fresh Ubuntu or Debian install, `python` is not on `PATH`. Use `python3`. Creating a virtual environment also needs the `python3.12-venv` package, because the base Python install does not include `ensurepip`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m civic_agent
pytest
```

The installed command is `civic-agent`. It runs the same demo as `python -m civic_agent`.

What the default command does:

1. Asks, as an analyst, about a fictional pier closure. The model calls a reports tool and a task-log tool, then submits a brief with source ids.
2. Asks a follow-up on the same thread, so you can see the checkpointer keep the first turn.
3. Tries to record a note as the role from `--role`. The default role is analyst, which cannot write, so nothing is saved. `--role operator` pauses before the write.

```bash
python -m civic_agent --role viewer          # the task log tool is hidden
python -m civic_agent --role operator --approve  # let the paused note save
python -m civic_agent --role operator --reject  # refuse the note
python -m civic_agent --question "What is the Pier 3 training window?"
```

`--approve` and `--reject` apply only in the same process as the pause. A later command starts a new demo and does not resume it. The in-memory checkpointer does not survive the process.

## Call OpenAI

The live path is off unless you ask for it. The key stays in the environment. This program never prints it.

```bash
cp .env.example .env
# put your key in .env as OPENAI_API_KEY
python -m civic_agent --live --question "What is the Pier 3 training window?"
```

`--live` sends the system prompt, the tool schemas, and the retrieved excerpts to OpenAI. Keep exercising with the fictional records.

`OPENAI_MODEL` defaults to `gpt-4.1-mini`. Any tool-calling chat model works. Passing `openai:<name>` to `create_agent` is the model-agnostic seam, so you can swap the model without moving the data.

## Read the code in this order

| File | What it teaches |
| --- | --- |
| `src/civic_agent/retrieval.py` | RAG without a model. Bag-of-words vectors, cosine similarity, citations, and two guards on text that came back from a source. |
| `src/civic_agent/tools.py` | `@tool`, the docstring as the model's instructions, `ToolRuntime`, a Pydantic tool schema, `return_direct`, and `adapt_callable` (the shape of an MCP tool). |
| `src/civic_agent/study_model.py` | The chat-model interface: `bind_tools` and `_generate`. This class is what the tests and the default CLI use instead of a provider. |
| `src/civic_agent/harness.py` | `create_agent`: system prompt, middleware, human approval, checkpointer, thread id. |
| `src/civic_agent/context.py` | Role and operator id. This is per-call context, not chat history. |
| `src/civic_agent/settings.py` | The API key stays in the environment. |
| `src/civic_agent/__main__.py` | The demo. |
| `tests/` | The behavior above, locked in, with no network. |

## The loop

An agent is a model calling tools until the task is done. The harness is the prompt, the tools, and the middleware around that loop.

```text
you  ->  model  ->  search_training_reports  ->  model
                 ->  search_task_log          ->  model
                 ->  submit_mission_brief     ->  done

file_task_note is different: the graph pauses, a person approves or rejects,
and only then does the function run.
```

`create_agent` builds that loop as a LangGraph graph. That is why a checkpointer can save the thread, and why an interrupt can stop a write and resume it later with `Command`.

Saved notes and the search index are different stores. `file_task_note` appends to the operator's task log for this process. `search_task_log` searches the fictional index built at startup, so a note you just saved is not in those results.

## Security choices in this lab

- The default model is local. Nothing is sent to a provider unless you pass `--live`.
- `OPENAI_API_KEY` is never copied onto the settings object, so a log of settings cannot print it.
- Tools enforce their own limits: empty queries are rejected, and a search cannot ask for more than three hits.
- A retrieved line is dropped only when it contains one of four phrases: `ignore previous instructions`, `ignore all previous`, `print the system prompt`, or `reveal the system prompt`. Matching ignores case and collapses whitespace inside the line. A paraphrase that avoids those phrases is returned whole. Email addresses in the records are replaced before the model sees them. `PIIMiddleware` does the same kind of pass on the user message.
- A viewer is not shown the task log. An analyst is not shown the write tool. An operator is shown the write tool, and the write still waits for approval.
- The audit record stores the tool name, the argument names, the operator id, and the status. It does not store the note text. The demo transcript redacts a tool argument named `note` as well, printing `[redacted]` instead of the text. The user's own message is still printed.
- The checkpointer is `InMemorySaver`. The thread dies when the process exits. A deployed agent would use a database-backed saver, and the resume call would look the same.

## What the tests cover

`pytest` never calls a model provider.

- Retrieval ranking, the split between reports and the task log, and the two text guards.
- Which tools each role is allowed to see.
- An analyst brief that cites `DOC-PIER-14` and `TASK-441`.
- A viewer brief that cannot cite the task log and says so.
- A note that is not saved until someone approves, and is not saved when someone rejects it.
- A second turn on the same thread still containing the first user message.
- An email address in the user message being redacted.
- A bad tool argument coming back as a tool message instead of crashing the run.

## License

Civic Agent is released into the public domain under [The Unlicense](LICENSE).
