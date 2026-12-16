# Toolbelt (tb) assessment — 2026-12-13

Tests: 61 passed in fresh venv, pyflakes clean.

## Improvements

1. **Bash snapshot cost.** `_snapshot_workspace` copies and SHA-256s the whole workspace on every command that may mutate. Use reflink/hardlink copies (`os.link`/`cp -al`) or compare mtime+size before hashing; the hash-everything path is O(workspace) per Bash call.
2. **Global mutation lock.** `_MUTATION_LOCK` serializes all Write/Append/Edit across every project. A per-project lock preserves correctness and removes needless contention.
3. **WebFetch SSRF is TOCTOU.** `_validate_public_url` resolves DNS, then httpx re-resolves — a rebinding answer slips past the check. Pin the validated IP (custom transport / connect-time check) instead.
4. **Stream retry is 429-only.** `_stream` never retries mid-stream transport failures. Add bounded retries for connection errors before the first chunk.
5. **Trim loses continuity entirely.** `context.fit` drops turns with only a "dates filed under" note; a short rolling summary of dropped turns would keep long projects coherent without a full summarizer.
6. **`turn_lock` + `_turn_worker` are redundant** — two overlapping cancel/serialize mechanisms; pick one.
7. **editor.py touches a Textual private API** (`_rewrap_and_refresh_virtual_size`); pin the dependency range or switch to public refresh.
8. `_mask_paths` is correct-ish but very hard to review; add a test table for its cases (protected ancestor of workspace, `.env` under a root, etc.).

## Issues found

1. **`provider.run_turn` max_tokens squeeze:** `min(max(MAX_TOKENS, window//2), window - prompt_est - 64)` can yield 1 token when prompt_est is near the window — the model then hits the cut-off path instead of getting the clear "context too large" error. Lower bound should trigger the same error.
2. **`open_project` ordering:** `ToolContext` is built and `write_roots` validated *before* `p.workspace.mkdir`; if mkdir fails (permissions), Bash/Write still believe the workspace is writable.
3. **`diffstore.diff_path`/`is_diff_path`** raise/return on `relative_to` failure — `diff_path`'s ValueError is uncaught for paths outside the workspace; currently callers keep paths inside, but it's a latent crash.
4. **`_check_fresh` uses mtime_ns equality** — filesystems with coarse timestamp granularity (1 s) can miss same-second external changes; hash-on-read would be safer.
5. **`_clean_env` strips any env var containing TOKEN/SECRET/PASSWORD** — silently breaks legitimate tooling (e.g., a git credential helper) with no diagnostic.
6. **`heal()` sets `arguments="{}"`** for unparseable calls, then those calls *are executed* — producing generic KeyError errors rather than a clear "arguments were corrupt" message.
7. **`fs_append` reads the entire file** before checking the size cap — bounded by `MAX_WRITE_BYTES`, but the cap check forces a full read+concat even when it would fail.
8. **`Provider.think_rejected` is global**, reset per-project on cycling — a rejection learned in one project re-trials in another; minor, but state placement is odd.