# toolbelt

A lean terminal coding harness for any OpenAI-compatible inference server
(llama.cpp, vLLM, SGLang, LM Studio, Ollama's `/v1`, hosted gateways).

Work happens in **projects**. A project is an active context, its complete
chat logs, and a workspace directory. Each project has its own memory, so
projects never contaminate each other; switching projects swaps it all.

## Install

    sudo apt install python3-venv bubblewrap ripgrep poppler-utils
    ./install.sh        # venv, starter config.json
    ./tb

## config.json

    { "ip": "192.168.1.50:8080", "endpoint": "/v1", "key": "" }

`ip` is host:port (a scheme like `https://` is allowed). `key` is sent as a
bearer token if set. Models come from `GET /models`, and so does the context
window when the server reports it (`max_model_len`, `context_length`,
`meta.n_ctx_train`, ...); otherwise 32k is assumed.

## Keys

| Projects | | Chat | |
|---|---|---|---|
| enter | open | enter / ctrl+j | send / newline |
| n | new (name + optional workspace dir) | esc | interrupt turn, else back to projects |
| i | import an existing directory | F3 | next model from the server |
| d | delete (moves to `data/trash/`) | | |
| q | quit | F6 | thinking: auto, off, low, medium, high |
| | | F7 | expand/collapse thinking pane |
| | | ctrl+b | file pane (open by default) |
| | | ctrl+t | stats pane (closed by default) |

The left file pane shows the workspace tree, with dotfiles hidden unless
the Show hidden checkbox is ticked. Activating a file offers
Edit, Diff, Cancel, or Delete (with confirmation). Edit is a fullscreen
syntax-highlighted editor with mouse selection, cut/copy/paste, Save/Exit
buttons, and ctrl+s; the Save button changes colour while the file is dirty.
Diff is a fullscreen split of the previous version (left, from `.diff/`,
removed/changed lines highlighted red) and the current file (right,
added/changed lines highlighted green), each with its own Save button, Exit on the right
only, synced scrolling, and a big REVERT button at the bottom that
switches the two files (disabled when the previous version is empty).
Changed files keep exactly one previous version under `workspace/.diff/`,
mirroring their relative path; editor saves, Write/Edit, Bash changes, and
deletes all feed it. Bash snapshots the workspace only when the command
may mutate files; clearly read-only commands skip it. Glob and Grep skip `.diff/`, so previous versions do
not leak back into the model's context. The right stats pane shows
system specs (CPU, RAM, disk, temperature, GPU via
nvidia-smi), endpoint reachability, model and window, the context gauge, and
token usage (per project, plus a 24 h graph).

## Context and memory

Everything that hits the model's context is appended to
`logs/YYYY-MM-DD.log` as it happens, with a source tag: `[chat]`,
`[reasoning]`, `[system]`, `[tool schemas]`, `[request]`, `[tool call]`,
`[tool result]`, and source-specific tags such as `[websearch query]`,
`[websearch result]`, `[webfetch query]`, `[webfetch result]`,
`[file read result]` and `[bash result]`. Tool calls are logged with their
full arguments and tool results in full as returned by the tool; when a
result is cut for context, the exact context version is logged too. That log
is the full record. (Bash itself caps each output stream at 80k bytes and
marks anything dropped.)

Kept turns are chat only, in both the UI and active context: once a turn
finishes, its tool calls, tool results and reasoning are trimmed out,
leaving the user message and final assistant text. Local models need the
room; the trimmed material stays searchable in the tagged logs.

There is no compaction or summarising. When the active context reaches 80%
of the window, every turn except the last 4 is dropped from context, and the
system prompt names the dates those turns are filed under. The agent looks
things up with:

- `log_search(query)`: keyword (BM25) search over the project's logs, with a small recency bonus
- `date_search(date_from, date_to?, query?)`: one date or a range, searched or read in order
- `log_dates()`: which days have logs
- `log_read(ref | date)`: a search hit in full, or a whole day

The index (`logs.db`, SQLite FTS5) is incremental and can be rebuilt from the
logs: delete it and it regenerates. Search is keyword-only, so the agent should
query with the words that were actually used.

## Tools

`Read Write Append Edit Glob Grep Bash WebSearch WebFetch` and the four log tools.
They run in-process with no MCP, in order. Writes are allowed only inside the
project's workspace. Reads and `Bash` are confined to the project directory
(plus a custom workspace outside it, when configured); `.env` files inside
the project are still refused/masked. `Bash` runs `bash -c` under
bubblewrap with only system runtime dirs and the project visible, a private
`/tmp`, and network on. `WebFetch` refuses
non-public addresses. Tool output over 32k chars is cut in context and
saved whole under `spill/`, and the marker gives the path.

A reply that hits its token limit (or loses the server) inside a `Write` or `Append`
keeps what arrived: it is saved up to the last whole line and the model is told to
continue with `Append`. An existing file is never replaced by half a new one.

## Layout

| File | Role |
|---|---|
| `toolbelt.py` | Textual app: projects screen, chat screen, project hotswap |
| `panel.py` | side panel |
| `editor.py` | fullscreen editor and split diff screens |
| `diffstore.py` | one-version-back store under `workspace/.diff/` |
| `provider.py` | the endpoint: streaming, tool loop, thinking params, usage |
| `context.py` | token estimate, trim at the cap, tool-output spill |
| `logmem.py` | daily logs, index and search |
| `tools.py` | tool schemas and implementations |
| `projects.py` | project folders |
| `sandbox.py` | write roots and the bubblewrap command |
| `config.py` | paths and config.json |

Data lives in `data/` (`$TOOLBELT_DATA` overrides it):

    data/projects/<slug>/{project.json, logs/, logs.db, spill/, workspace/}
    data/token_usage.csv   data/toolbelt.log

## Tests

    .venv/bin/pip install -r requirements-dev.txt
    .venv/bin/python -m pytest -q tests

The tests use a throwaway data dir and a scripted fake
server, so they never touch your data or the network.
