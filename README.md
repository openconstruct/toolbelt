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
| s | storage for the selected project | | |
| q | quit | F6 | thinking: auto, off, low, medium, high |
| | | F7 | expand/collapse thinking pane |
| | | F8 | project context limits and API fields |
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
switches the two files. An empty backup can be restored. REVERT is disabled
when the backup is missing. Toolbelt stages both files and retains a recovery
copy under `data/recovery/` until the swap finishes. Reopening a project
recovers an interrupted swap. If the files changed again, Toolbelt leaves
them untouched and reports where the recovery copy is stored.

Editor conflicts offer Compare, Reload, Overwrite, and Cancel. Deletion
stops if the selected file changes during confirmation. The editor and
Write, Edit, and Append tools limit edits to 5,000,000 bytes per file.
Backup paths cannot use symbolic links.


Direct file edits keep one previous version under `workspace/.diff/`,
mirroring their relative path; editor saves, Write/Edit, Bash changes, and
deletes all feed it. Bash snapshots the workspace only when the command
may mutate files. One directory walk collects environment masks and snapshot
candidates. On compatible filesystems Toolbelt uses copy-on-write reflinks.
Other filesystems use bounded copies. Stable files are checked by metadata,
with byte comparisons for recent, coarse or changed timestamps. Editor and
agent freshness checks still use SHA-256. Bash backups are best effort.
The snapshot excludes
symlinks, `.diff`, `.git`, `__pycache__`, `.venv`, and `node_modules`.
Toolbelt warns when files exceed 10 MB, the snapshot exceeds 100 MB,
or a snapshot or backup fails. Glob and Grep skip `.diff/`, so previous versions do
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
full arguments. Toolbelt records each result once, along with a reference
and any instructions added when shortening the result for context. Bash
caps each output stream at 80k bytes and marks anything dropped.

Kept turns are chat only, in both the UI and active context: once a turn
finishes, its tool calls, tool results and reasoning are trimmed out,
leaving the user message and final assistant text. Local models need the
room; the trimmed material stays searchable in the tagged logs.

There is no compaction or summarising. By default, previous chat gets up to half
the prompt budget. At 80% of the prompt budget, at most four turns stay in
context. When older turns are removed, the
system prompt names the dates those turns are filed under. The agent looks
things up with:

- `log_search(query)`: keyword (BM25) search over the project's logs, with a small recency bonus
- `date_search(date_from, date_to?, query?)`: one date or a range, searched or read in order
- `log_dates()`: which days have logs
- `log_read(ref | date)` retrieves a search hit, a tool result or a day, with paging.

## Storage

Press **S** on the Projects screen to see the selected project's file sizes,
including its workspace, backups, logs and search index. These are logical
file sizes. Shared filesystem blocks can make actual disk usage differ.
Trash and application diagnostics are reported separately across projects.

Toolbelt keeps today and the preceding six calendar days uncompressed.
When a project opens, and after turns on subsequent days, a background
worker compresses older daily logs to `YYYY-MM-DD.log.gz` using gzip level 3.
It verifies decompressed bytes against the source SHA-256, publishes the
archive and syncs the directory before removing the unchanged original.
If two copies disagree, Toolbelt leaves both in place. **Archive logs**
runs the same process manually on the selected project.

The SQLite FTS5 search index stores search terms and log locations.
The first open rebuilds an older index from the transcripts. Both formats
support search, date ranges and recovery. Retrieving an older hit may take
longer because gzip reads from the start of the day. No temporary
decompressed logs are written. **Compact index** optimizes and vacuums
the selected project's SQLite database.

**Clean spills** asks before deleting legacy output files whose name and
digest match Toolbelt's format and which have no references in saved state
or daily logs. **Empty trash** permanently removes the confirmed set of
trashed projects, including their local workspaces. It leaves external
workspaces alone. Neither action runs automatically. Diagnostic logs
rotate at 2 MiB with three backups. Conversation logs do not expire.

## Tools

`Read Write Append Edit Glob Grep Bash WebSearch WebFetch` and the four log tools.
They run in-process with no MCP, in order. Writes are allowed only inside the
project's workspace. Reads and `Bash` are confined to the project directory
(plus a custom workspace outside it, when configured); `.env` files inside
the project are still refused/masked. `Bash` runs `bash -c` under
bubblewrap with only system runtime dirs and the project visible, a private
`/tmp`, and network on. `WebFetch` refuses
non-public addresses. Results over their tool budget show a head and tail in
context. Use the marker's `log_read` reference to page through the full result.
Byte positions in references such as `2026-12-04@1750+40000` refer to the
uncompressed log and remain valid after archiving.

A reply that hits its token limit (or loses the server) inside a `Write` or `Append`
keeps what arrived: it is saved up to the last whole line and the model is told to
continue with `Append`. An existing file is never replaced by half a new one.

### Searching source files

Grep accepts a regex in `pattern`. For source text like `open(`, set
`literal=true`. Use `path` for a directory or file and `glob` for a filter
such as `*.py`. Wildcards in `path` also work. Ripgrep follows ignore rules
unless `no_ignore=true` and uses PCRE2 for lookarounds when available.
The GNU grep fallback supports basic file filters and extended regexes.
Follow the returned zero-based `offset` for additional pages.

### Repeated actions and reply space

Toolbelt gives the model guidance on the second identical request and result.
Repeated failed Edits count together per file. Four occurrences in eight
rounds can stop a turn. A batch counts once, new results in the batch prevent
a stop, and successful file edits reset the history. The next user message
starts fresh. Repeated Reads still check the file on disk but can return a
short notice when the same page is already visible.

## Context limits

Press F8 between turns. Blank fields follow the selected model. Ctrl+S saves
overrides for this project across model changes. Escape discards edits.
Reset to Auto clears the draft, then Ctrl+S commits it. Lowering chat history
can remove older turns from future prompts. The original logs remain available.

Toolbelt uses model metadata and the server header to identify PolyStrata,
llama.cpp and vLLM. Unknown servers use the generic OpenAI-compatible profile.
Auto honors recognized fields in `supported_parameters`. Set a profile manually
to override detection. The response budget covers thinking, visible text and
tool calls together. Each request also fits the remaining estimated window.

An explicit thinking budget uses `reasoning_budget_tokens` for PolyStrata
and llama.cpp or `thinking_token_budget` for vLLM. F6 off skips that field.
For custom servers, enter the exact JSON field or dotted path the server
accepts, for example `options.num_ctx`. Toolbelt sends an explicit total only
when it knows the context field. Otherwise the reported window caps local
overrides. A mapped field requires server support. Check the server if it
rejects or silently ignores a field.

Without a native thinking field, exceeding the local thinking estimate
stops the stream. Hidden reasoning cannot be measured locally. A visible
answer limit keeps the text up to the estimate. Exceeding an argument or
call count limit stops the reply before dispatching any calls from it.

Tool result defaults scale with window size. At 32,768 tokens, Read gets
3,000 and Grep gets 1,500. Per-tool caps share the batch budget and available
prompt space. By default Toolbelt reserves 1,024 reply tokens (one quarter of smaller windows) plus
64 tokens of margin. If trimming cannot make room, the turn stops before
another request is sent. These budgets depend on estimated token counts.

## Project recovery

Only one Toolbelt instance can open a given project at a time. Close it
there to switch instances. The lock is released when the process exits.
Different projects can still be open at the same time. Missing imported
workspaces must be restored or remounted before opening.

Toolbelt checkpoints the user message and the completed turn in
`project.json` and `project.backup.json`. Tool calls and results are synced
to the daily log as they happen. They no longer trigger a full state rewrite.
Closing an unchanged project keeps its timestamp. Startup removes abandoned
Bash snapshots under the private staging directory, skipping active locks.
Opening a project cleans up its leftover state-file staging files while
holding the project lock. Workspace files and recovery journals are excluded
from this cleanup.

Opening a project with damaged state restores the checkpoint and preserves the damaged file as
`project.damaged-*.json`. Check the daily logs for newer entries. If neither
copy works, projects with a local `workspace/` can rebuild recent chat from
tagged daily logs. This fallback cannot recover settings or token counts.
Toolbelt reports projects it cannot recover and leaves their files in place.

A stream must send a completion marker or finish reason. Interrupted replies
are marked incomplete. Malformed events stop the turn. Toolbelt validates
tool arguments before dispatch and reports invalid calls to the model.

## Layout

| File | Role |
|---|---|
| `toolbelt.py` | Textual app: projects screen, chat screen, project hotswap |
| `panel.py` | side panel |
| `editor.py` | fullscreen editor and split diff screens |
| `diffstore.py` | one-version-back store under `workspace/.diff/` |
| `provider.py` | the endpoint: streaming, tool loop, thinking params, usage |
| `limits.py`, `settings.py` | backend profiles, context budgets and F8 editor |
| `context.py` | token estimate, trim at the cap, tool-output spill |
| `logmem.py` | compact index and search |
| `logfiles.py` | daily transcripts, compression and paged reads |
| `storage.py` | storage statistics and manual maintenance |
| `tools.py` | tool schemas and implementations |
| `projects.py` | project folders |
| `sandbox.py` | write roots and the bubblewrap command |
| `config.py` | paths and config.json |

Data lives in `data/` (`$TOOLBELT_DATA` overrides it):

    data/projects/<slug>/{project.json, project.backup.json, logs/, logs.db, spill/, workspace/}
    data/token_usage.csv   data/toolbelt.log

## Tests

    .venv/bin/pip install -r requirements-dev.txt
    .venv/bin/python -m pytest -q tests

The tests use a throwaway data dir and a scripted fake
server, so they never touch your data or the network.
