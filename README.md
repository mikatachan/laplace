# Laplace

**Priority-aware admission control plus idle and external-tenant model reaping for a *shared* local LLM inference pool.**

If you run multiple LLM workloads (agents, a bot, n8n/cron jobs) against **one** local inference server (LM Studio, Ollama) on a machine with **finite memory** (Mac unified memory, a single GPU), you hit memory contention: models pile up and OOM, idle models squat VRAM, concurrent loads collide, and a background job blocks an interactive one because there's no priority. Laplace manages that pool as a finite, contended resource.

> Status: **early / extracting.** The design runs in production (a multi-agent Discord bot on an M4 Ultra plus LM Studio). This repo is the standalone, engine-adapter extraction of that core. The LM Studio adapter is the reference; Ollama and vLLM adapters are the next to add.

---

## What's new

A [prior-art scan](#prior-art--where-laplace-fits) found that the *basic* pieces (an admission cap and idle TTL for models **you** loaded) are commodity (LM Studio's own TTL/Auto-Evict, Ollama `keep_alive`, llama-swap, LocalAI, llama.cpp router). What no surveyed tool does:

1. **Reap *external* models**, models loaded by **other processes** sharing the same server, safely, using the server's **own per-model activity signal** (e.g. LM Studio `lms ps --json` `status`/`lastUsedTime`/`queued`), with a sustained-idle gate and a pre-unload re-check. Every existing tool only manages models *it* loaded or processes *it* spawned. Laplace is a background observer/reaper that co-exists with other independent tenants on the pool.
2. **3-tier admission priority** (interactive / scheduled / background), *server-derived*, so a background load is held until interactive capacity is confirmed, not just a flat queue.

If you don't have other processes sharing your server and you just want idle-unload, your runtime already does that, so you may not need this.

---

## Core (engine-agnostic) plus adapters

```
your dispatch ── admit(model, ctx, priority) ─► Broker (memory-fit + heap priority queue + backpressure)
                                                   │ request_free ▲ notify_freed
                                                   ▼              │
                                                 Reaper (sweep, tiered TTL, external-tenant reap)
                                                   │ via
                                                   ▼
                                            InferenceAdapter  ◄── LMStudioAdapter (reference)
                                            (list_loaded / footprint /            OllamaAdapter (todo)
                                             ensure_loaded / force_unload /        vLLMAdapter (n/a)
                                             activity: status/last_used/queued)
```

- **Broker**: `admit()` gates on memory fit; heap priority queue; 503-style backpressure; evicts only via the Reaper.
- **Reaper**: 60s sweep, tiered idle TTL, and the external-tenant reap (the distinctive part). Sole owner of unloads.
- **Priority**: 3 server-derived tiers.
- **InferenceAdapter**: the small engine boundary you implement per runtime.

## Engine fit by runtime

| | LM Studio | Ollama | vLLM |
|---|---|---|---|
| Shared multi-model pool | yes | yes | no (one model per `serve`) |
| Built-in idle unload | no, Laplace owns it | **yes** (`keep_alive`) | n/a |
| **What Laplace adds** | the whole stack | **priority admission + external-tenant reap** (Ollama lacks priority) | doesn't fit the pool model |

Best fit: **LM Studio-style shared multi-model servers with multiple independent clients.** Useful on Ollama for the *priority/admission* layer. Not a fit for single-model-per-process vLLM.

## Install

```sh
pip install .          # regular install
pip install -e .       # editable (dev); needs pip >= 21.3 (PEP 660); run `pip install -U pip` if older
```

Stdlib-only core (no runtime deps); `pytest`/`pytest-asyncio` only for the test suite. Verified end-to-end against live LM Studio: a fresh venv with nothing but this package installed can admit, load, and reap a real model.

## Quick start (LM Studio)

```python
from laplace import ContentionBroker, Reaper
from laplace.adapters.lmstudio import LMStudioAdapter

adapter = LMStudioAdapter()
reaper = Reaper(adapter, keep_loaded={"nomic-embed-text"})
broker = ContentionBroker(adapter, reaper, budget_mb=87040)
reaper.start_sweep_loop()

decision = await broker.admit(model_id, context_length, priority="interactive")
if decision == "backpressure":
    ...  # 503 / retry

reaper.acquire(model_id)
try:
    await adapter.ensure_loaded(model_id, context_length)
    ...
finally:
    reaper.release(model_id)
    await broker.done(model_id)
```

*(API is settling as the extraction lands; see `EXTRACTION.md`.)*

### Optional remote backends

`laplaced.toml` may declare an OpenAI-compatible remote backend. A backend is
inert until a `[placement]` entry names it; `axis` is the built-in local
backend. Credentials are obtained from `auth_command` at startup and after a
401, retained only in process memory, and never written to status or logs.

```toml
[backends.shinobi]
url = "http://shinobi.example:1234"
alt_urls = ["http://shinobi-tailnet.example:1234"]
slots = 1
probe_model = "google/gemma-4-e4b"
auth_command = ["credential-helper", "read", "shinobi"]

[placement]
"bot:google/gemma-4-e4b" = ["shinobi", "axis"]
```

Remote host state and per-model state are available at `GET /fleet/status`.
Model-level failures (`upstream-5xx`, `first-byte`, and
`upstream-inband-error`) mark only that backend/model pair DOWN; connection
failures, request authentication failures, and `probe-connect` mark the whole
backend host DOWN. Two successful probes, 120 seconds apart, recover host and
model states. `probe-timeout` is
reported separately from `probe-connect`. HTTP 400/404/429 and 5xx fallbacks
include a sanitized, length-limited upstream error message in the route log;
the in-band reason does the same. Omitting `[placement]` performs no credential
command, probe, or remote request.

For a 2xx non-stream response, laplaced inspects the response body before
committing it. For a stream, it buffers at most the first SSE event or JSON
value (bounded to 64 KiB). An initial `{"error": ...}` produces
`fallback:upstream-inband-error` and tries the next placement instead of
relaying the error as a served response.

### Opt-in governed REST authentication

Caller authentication and local-upstream credential injection are disabled by
default. Merely installing or restarting this revision therefore preserves the
existing routes and Authorization forwarding. Enforcement starts only when the
top-level boolean below is explicitly present and true:

```toml
governed_rest_auth = true
upstream_auth_command = ["credential-helper", "read", "axis.laplaced.upstream"]

[origins]
hermes = "interactive"
bot = "interactive"
default = "scheduled"

[caller_verifiers]
hermes = "sha256:<at-least-16-byte-salt-hex>:<sha256-digest-hex>"
bot = "sha256:<at-least-16-byte-salt-hex>:<sha256-digest-hex>"
```

The operator-side provisioning helper must generate each verifier from a
separate random bearer token without printing that token. Configuration must
contain exactly one verifier for every non-default origin; raw caller tokens
and the LM Studio key never belong in TOML. Enabling the flag without complete
verifiers or a fixed-argv upstream helper fails startup.

When enabled, only origin-prefixed inference and models routes exist. The
bearer token must map to the path origin; missing/invalid credentials return a
fixed 401 and cross-origin credentials return a fixed 403. `/readyz` and
`/fleet/status` also require any configured caller token, while `/healthz`
remains unauthenticated liveness. Laplaced strips the caller Authorization
header and injects the helper-provided upstream credential. Bare `/v1/...`
routes are absent.

When the same flag is enabled, three authenticated operational probes are
also registered:

- `GET /ops/upstream-listener` performs only a bounded TCP connect to the local
  LM Studio REST port and reports whether it is listening.
- `GET /ops/upstream-api` requires an authenticated `200` from `/v1/models`
  with an OpenAI-compatible list shape.
- `GET /ops/catalog/{model}` runs a bounded `lms ls --json` inventory and
  distinguishes an available model, a missing model, and a control-plane
  failure.

The aggregate `/readyz` uses the strict API probe only in enabled mode. With
the flag absent or false, these routes do not exist and the legacy readiness
semantics—including treating any upstream HTTP response as reachability—remain
unchanged.

### Opt-in in-flight progress

`GET /inflight` lists in-progress proxied `/v1/chat/completions` requests from
configured origins, so a watcher can tell a long stream that is producing text
from one that is stuck. It is off by default: with `origins` empty (or the
table absent) no record is kept and the endpoint returns an empty list.

```toml
[inflight]
origins = ["hermes"]
tail_chars = 400
```

```json
{"inflight": [{"origin": "hermes", "model": "m", "stream": true,
  "started_at": 1762540000.1, "admitted_at": 1762540000.2,
  "first_byte_at": 1762540001.0, "last_chunk_at": 1762540042.5,
  "bytes": 18234, "chunks": 311, "tail": "...last 400 characters",
  "observer_failed": false}],
 "now": 1762540043.0}
```

Times are Unix epoch seconds; `admitted_at` is null for remote backends.
`tail` holds the last `tail_chars` characters of the streamed
`delta.content` and `delta.reasoning_content` (or `delta.reasoning`) text,
parsed from complete SSE `data:` lines; unparseable lines still count toward
`bytes`; lines over 64 KiB are not parsed. Each chunk is recorded only after it
is written to the client, so the relayed stream is unchanged. If recording a
chunk ever raises, the stream continues untouched, `observer_failed` becomes
true and that record stops updating. A record is removed when its request ends, for any
reason. Records live in memory only, and tail text is never logged. The
endpoint answers loopback peers only (403 otherwise) and, with
`governed_rest_auth`, needs the same caller token as `/fleet/status`.

### Opt-in live-memory admission

By default a cold load is admitted when the static `[model_footprint_mb]`
figures sum under the budget. That sum ignores context, parallel slots and
what else is using memory. With the flag below, laplaced instead admits a
cold load only when its cost fits in live headroom:

```toml
live_memory_admission = true
file_cache_reclaim_margin = 0.05
```

- **Cost** = weights + KV + overhead. Weights come from the `lms ls --json`
  `sizeBytes` for the model, or from `[model_footprint_mb]` when the catalog
  has no figure. KV = per-layer K+V bytes from the model's `config.json` (under
  `~/.lmstudio/models/<path>`) x context length (sliding layers stop at their
  window; linear-attention layers are skipped) x parallel (`[model_parallel]`).
  Overhead is 10% of weights, or the fraction set for the model in
  `[model_runtime_overhead]` (see below).
- **Headroom** is read from `vm_stat` at each decision: free + speculative +
  file-cache credit, minus compressor growth since the previous reading, capped
  by the room left under `iogpu.wired_limit_mb`. The candidate file pool is
  `min(active + inactive, max(0, file-backed - speculative))`; subtracting
  speculative avoids counting it twice. The file-cache credit is that pool
  multiplied by `1 - file_cache_reclaim_margin` (default `0.05`). These values
  are MiB despite the legacy `*_mb` names. Setting
  `file_cache_reclaim_margin = 1.0` disables the file-cache credit and is more
  conservative than pre-PR behaviour, which credited `clean_inactive`; the real
  rollback is reverting the commit. Restart laplaced after changing it.
- **Reserved first**: the full KV a busy resident model can still grow to at
  its loaded context (busy = in flight through laplaced, or `lms ps` reports it
  as not idle, with unknown status, or with queued requests), plus the full
  cost of admitted loads that are not resident yet.
- **Busy models are never evicted** on this path, whatever laplaced's own
  refcount says.
- **Context must be covered**: a request rides on a resident instance or a
  pending load only when that instance's context is at least the request's.
  A larger context than a pending load waits; a larger context than a resident
  instance is a new cost decision.
- **Architecture lookup**: `config.json` is found under the models directory via
  the catalog entry's `indexedModelIdentifier`, then its `path`. Hub entries whose
  path is not on disk fall back to the conservative KV estimate (256 KiB per
  token per sequence, i.e. 32768 MiB at 131072 context), which can hold loads in
  the queue; the log names it `kv=no-architecture`.

### Per-model KV fallback

For a model without readable architecture metadata, configure a positive integer
number of bytes per token per sequence:

```toml
[model_kv_bytes_per_token]
"org/model" = 40960
```

The value replaces the 256 KiB fallback only when architecture metadata is
unavailable; a readable `config.json` takes precedence. The log marks this as
`kv=bytes-per-token-override`. It is per sequence to match the existing KV
calculation: laplace multiplies it by context length and `[model_parallel]`, or
by four when parallel is unconfigured. Include a suitable safety margin in the
configured value.

Per-model context, footprint, parallel and KV tables also try the request ID,
its base ID and bare name, followed by those forms of the catalog model key
and identifier when no existing table match is found. Existing context exact
matches and adapter base matches retain precedence, including normalized key
collisions. Non-table values for these tables are configuration errors.

### Per-model runtime overhead

The overhead term defaults to 10% of weights. For a model whose measured peak
is lower or higher, set a fraction of weights between 0 and 1:

```toml
[model_runtime_overhead]
"org/model" = 0.03
```

At cost time laplace looks up the requested id, then that id without a `:N`
instance suffix, then the bare name after its last `/`. It then tries the same
three forms of the matched catalog entry's `modelKey` and `identifier`, so
every id of one model finds the same entry. The first match wins, so a request
for `org/model` uses `"org/model"` over `"model"` when both are set. This table never changes
which model a request resolves to. Models without an entry keep 10%. A value
that is not a number, is negative, or is above 1 is a config error, as is a
non-table value. Lowering the
fraction admits loads that the default would hold, so base it on a measured
peak.

If the cost does not fit, idle models are evicted when their weights would
cover the shortfall. Freed memory is measured with `vm_stat`, not inferred
from file size. Otherwise the request waits for `admit_timeout_s` and then
gets the usual 503. An unreadable `vm_stat` or an unknown cost also means
wait, never load. Each decision logs one `load decision` line with every term;
`basis=estimate(...)` names any term that was not derived from observed data
(footprint-table weights, missing `config.json`, unpinned parallel, sized as 4).
Requests for a model already resident at a sufficient context do not need a
new load and are admitted as before.

### Opt-in fit-sized context and measured eviction

Both need `live_memory_admission = true` and are off by default. To enable,
add to `~/.laplace/laplaced.toml` and restart laplaced:

```toml
fit_context_admission = true
measured_eviction = true
# fit_context_min_output_tokens = 8192   # default
# fit_context_output_from_window = false   # default
# unlisted_model_max_context = false       # default
```

- **`fit_context_admission`**: each request gets a context need: the request
  body's UTF-8 byte count plus 1024 for chat-template tokens (an upper bound
  without a tokenizer: byte-level tokenizers emit at most one token per byte,
  and the body also carries JSON syntax; about 4x the real count for English),
  plus
  `max_tokens` / `max_completion_tokens` / `max_output_tokens` when sent, else
  `fit_context_min_output_tokens`. A need above the `[model_context]` value is
  treated as that value. When the cost at the configured context does not fit,
  laplaced loads at the largest context that does fit (searched with the same
  KV formula, so sliding-window layers are priced correctly), provided it is at
  least the need. If even the need does not fit, the request queues as before.
  Requests are never truncated. The chosen context is reserved, priced and
  passed to `lms load --context-length`. A resident instance serves a request
  only if its context covers that request's need. A request that rides on a
  pending load gets that load's context, so whichever request reaches the
  loader first loads at it. If the resident context is
  smaller, the request waits until the reaper's idle unload removes that
  instance, because laplaced does not load a second instance next to it.
  The log line shows `need_ctx`, `configured_ctx` and `fit_ctx`. Output
  beyond the loaded context is not available to a request that sent no
  `max_tokens`. KV is always priced at the context that is actually loaded.
- **`measured_eviction`**: the idle-victim credit (weights + overhead) leaves
  out KV and allocator memory, so it can predict "eviction will not help" when
  it would. With this flag, a request whose shortfall exceeds that credit still
  gets one eviction pass, as long as eligible victims exist (idle, managed, no
  reservations; busy and external models are never evicted). Then laplaced
  measures headroom again and runs the full fit check. This happens at most
  once per request: a request that still does not fit waits, and it never
  evicts again on a later wake, by either the measured or the credit-based
  path (`decision=evict-measured` in the log).

- **`fit_context_output_from_window`** (off by default, needs
  `fit_context_admission`): a request that sends no `max_tokens` (or
  `max_completion_tokens` / `max_output_tokens`) uses the model's configured
  context as its output allowance instead of `fit_context_min_output_tokens`,
  so output room depends on the task and the model rather than a fixed floor.
  A caller's own limit still wins. Its need is then always the configured
  context, so such a request cannot use a smaller fit-sized load: it waits for
  a load at the configured context unless `fit_context_best_effort` caps the
  need.

- **`unlisted_model_max_context`** (off by default): use LM Studio's catalog
  maximum context for models absent from `[model_context]`. If unavailable,
  use `default_context_length`. Explicit model contexts remain unchanged. Enable
  `fit_context_admission` and preferably `fit_context_best_effort` to size loads
  to available memory; otherwise a 1M-token window loads at full size.

Rollback: set either flag to `false` (or delete the line) and restart laplaced.

`fit_context_best_effort = true` (also off by default, needs
`fit_context_admission`) changes two waits:

- **Need above capacity.** Capacity is available headroom, plus the weights +
  overhead of a resident copy of the same model and of idle evictable models.
  KV is not credited: an unload frees less than a copy's full cost, and
  crediting it made a replace reload the model at a smaller context. When the
  need costs more than capacity, waiting cannot help, so the need is capped at
  the largest context that fits capacity, and never below a resident copy's
  context (log `reason=need-exceeds-capacity capped_ctx=...`). A resident copy
  at or above the cap is used as is (`reason=need-capped-to-capacity`); otherwise the
  request loads at the fitted context. Busy and external models count as
  unavailable, so a request can be capped when waiting for them would have
  given it the full need. The need is an upper bound, so a capped request
  usually still fits; if its prompt does not, LM Studio fails it.
- **Idle smaller copy.** A resident copy of the model below the need is
  unloaded at once (`decision=replace`) when it is idle, managed and has
  nothing in flight or reserved, instead of waiting for the reaper's idle
  unload. At most once per request, and only when the (capped) need costs at
  least 2048 MB more than the copy: that covers the headroom drift between
  turns and skips a ~18 s reload for a small gain. Otherwise the copy is used
  as is (`reason=replace-gain-below-threshold`).

`fit_context_word_estimate = true` (off by default, needs
`fit_context_admission`) tightens the prompt part of the need. Message text
(`content` strings and `text` parts) is costed per word instead of per byte:
a word from the generated lists in `laplace_serve/_token_words.py` costs 1 or
2 tokens (lowercase or capitalised, a single space before it is free), a run
of k spaces costs ceil(k / 16), and every other character keeps one token per
byte. JSON syntax, tool schemas and tool-call arguments stay at bytes, because
templates can expand them (Qwen3-Coder renders each tool parameter as XML).
The 1024-token template allowance and the output allowance are unchanged.

Measured offline on five local tokenizers (GLM-4.5-Air, gpt-oss-120b,
Qwen3-Coder-30B, Qwen3-Next-80B, Gemma 4 26B), chat template applied, on
synthetic requests built from site-packages code and docs that the word lists
were not drawn from (13 requests, 65 counts): the median estimate fell from
3.89x to 2.20x the real prompt tokens (worst 5.70x to 3.14x, lowest 1.83x).
No seeded adversarial request (digits, punctuation, CJK, emoji, empty
messages, base64, hex, minified JSON, code, random words, listed words only)
was estimated below its real count; the corpus and counts are in
`tests/test_need_estimate.py`. It is an empirical bound like the byte one:
text made only of listed words is estimated at its exact count, so the
template allowance is the margin there. The word lists hold only for the
tokenizers they were checked on: after adding a model with another tokenizer,
run `scripts/gen-token-words.py --check` with its directory, and re-measure
with `scripts/measure-need-estimate.py`. Costing a 480 KB body takes about
25 ms on the event loop. Rollback: remove the line and restart laplaced.

### Queue and backpressure log lines

A queued request is evaluated again on every wake. Each request logs a
`decision=queue` line only when its reason changes (for a memory shortfall:
the 2 GB shortfall bucket and the `blocked=` set), or once a minute while it
stays the same; that line ends in `suppressed=<n>`, the number of identical checks
not logged. Shortfall lines carry `blocked=<id>:<reason>,...` for each
resident that cannot be evicted: `in-flight`, `busy-sibling` (another instance
of the same base is in flight), `reserved`, `sibling-reserved`,
`reported-busy`, or `ineligible` (keep_loaded, loading or external). When a
wait ends in backpressure the broker logs `decision=backpressure` with that
request's `last_queue_reason=`. On SIGTERM laplaced stops accepting, lets
in-flight requests finish for up to 2 s (`shutdown_timeout`), then cancels
the rest and waits up to 2 s more, so it exits 0 within about 4 s, inside
launchd's 5 s exit timeout; requests still running are cut. The repo plist
sets `ExitTimeOut` to 10 s for margin; it applies only after the plist is
reinstalled with `deploy/install-launchd.sh`.

### Opt-in: wake queued requests only on a state change

`wake_on_state_change = true` (off by default). Without it, a queued request
that evaluates and fails wakes the head of the queue as it parks, so two
queued requests of one tier wake each other in a tight loop: each pass is an
`lms ps` call plus a `vm_stat` read (about 20k evaluations in 0.5 s for two
parked requests in the test probe). With the flag, the broker counts state
changes that can let a queued request in: a request finishing, memory freed
by an unload, an unload ending, and an admit (a same-model request can ride
the new pending load). A request records the count it evaluated under. A wake
goes to the first request in priority order that has not evaluated since the
last change, or to nobody; a change that lands while a request is evaluating
makes it evaluate again instead of parking. A request that leaves the queue
(timeout, abandon, cancel, unknown model) passes on a wake it held. Changes
laplaced is not told about (memory freed by another process, a load
completing on its own) are caught by a backstop: every `waiter_backstop_s`
(default 5) the head of the queue evaluates once. Rollback: remove the line
and restart laplaced.

### Opt-in: one unload per model when evictions overlap

`refuse_double_unload = true` (off by default). Evictions choose victims from
their own `lms ps` snapshot and run outside the broker lock, so two queued
requests (or a request and the idle sweep) can pick the same idle model.
Without the flag both run `lms unload` on it and both count its memory as
freed. With the flag, a reaper unload skips a model whose base another reaper
unload is already unloading: the second eviction moves on to its next victim,
or reports that it freed nothing, and its request waits for the first unload's
wake. Trade-off: a second eviction that would have counted the shared unload
may now unload a different idle model instead. The log shows
`skip unload of <id> (<reason>): already unloading`. The flag also covers an
unload that does not overlap. When an eviction, sweep or duplicate reap picked
the model from an earlier `lms ps`, a fresh `lms ps` must still list that exact
id before `lms unload` runs. Otherwise the log shows
`skip unload of <id> (<reason>): no longer resident`. This costs one `lms ps`
per such unload. An empty listing (also what a failed `lms ps` returns) lets the
unload go ahead. Idle-delay and replace unloads are not re-checked. Rollback:
remove the line and restart laplaced.

### Opt-in: cancel a queued admission when its client disconnects

`cancel_admission_on_disconnect = true` (off by default). aiohttp does not
cancel a handler when its client disconnects, and the proxy's disconnect watch
only covers forwarding. Without this flag a request queued for memory keeps
being evaluated after its client left, and can still trigger an eviction and a
load for nobody. With it, the queued request checks the connection before each
evaluation, before any eviction or replace unload, and every second while
queued; once the client is gone it leaves the queue (`decision=abandoned` in
the log), holds no reservation, and starts no eviction, replace or load. An
eviction, replace or load that is already running is not interrupted. It is off by default because it can change
timing for live callers: today a retry can ride on a load that a dead request
started. Rollback: remove the line and restart laplaced.

### Opt-in: fail fast on an unknown model id

`fail_unknown_model = true` (off by default, needs `live_memory_admission`).
Without it, a request for a model that has no catalog size (`lms ls`) and no
`[model_footprint_mb]` entry queues with `reason=cost-unknown` until
`admit_timeout_s`, then gets a 503. Waiting cannot fix that. With the flag,
laplaced runs one fresh `lms ls --json` per request, outside the broker lock
(bypassing the 5 s negative cache); if that listing succeeds, is not empty,
holds only catalog entries and has none for the id, the request
gets an immediate 404 whose error names the id (`decision=reject
reason=unknown-model` in the log). If the listing fails, times out, or is
empty, the request queues as before and is not checked again. If the
listing finds the model (a download just finished), it is priced at once. A model
still downloading is not listed yet, so it gets the 404 until the download
completes; retry then. Rollback: remove the line and restart laplaced.

### Opt-in adoption of resident models at startup

Off by default. Which models laplaced manages is held in memory, so after a
restart every model the previous process loaded counts as an external tenant:
it is never offered for eviction and leaves only through the external-idle
sweep (idle past 300 s by the runtime's `lastUsedTime`, seen on two sweeps).
A request that needs that memory waits in the meantime with
`evictable_credit_mb=0`.

```toml
adopt_resident_on_start = true
```

With this flag, laplaced lists resident models once at startup and claims each
one (except `keep_loaded`) as managed, logging `adopted N resident model(s)`.
Adopted models can be evicted when idle and follow the managed-idle TTL from
startup. Live-memory admission still skips models the runtime reports as
busy, and the managed-idle sweep skips models it reports as active. Trade-off: a model that a client
outside laplaced loaded is adopted too, and is then reaped on laplaced's
managed-idle TTL rather than the runtime's `lastUsedTime`. Until laplaced
serves a request for an adopted model itself, every unload of it first lists
models again and skips it unless it is still resident, idle, with an empty
queue and an unchanged `lastUsedTime` (the external path's guard). This
narrows, but cannot close, the window in which an outside client starts work
just before `lms unload`. A failed listing is
logged and startup continues. Rollback: remove the line and restart laplaced.

Known race (accepted 2026-12-25, card 9d544e08): adoption runs once, on the
startup snapshot. On restart the old laplaced cancels an in-flight load after
the shutdown timeout, and LM Studio may still finish it. A load that lands
after the snapshot is not adopted: it stays external, is not offered for
eviction, and is normally removed by the external-idle sweep (300 s idle by
`lastUsedTime`, two sweeps). A request needing that memory waits meanwhile. It
stays external unless a request for that model is admitted (which marks it
managed) or duplicate reaping removes it as an idle duplicate. If the runtime
reports no `lastUsedTime`, the external-idle sweep never reaps it.
`tests/test_late_load_race.py` pins this.

## Prior art / where Laplace fits

See the assessment in `docs/`. Closest adjacent tools: **llama-swap** (own-process idle TTL), **ConductorAPI** (multi-runtime budgets+priority, early-stage), **ollamaMQ** (Ollama request-priority proxy), **LocalAI** (LRU + idle watchdog). None do external-tenant-aware reaping.

## Limitations
- Leans on the runtime's activity-signal schema (`lms ps --json` fields), which is undocumented and could drift; fails safe (unknown means don't reap).
- Shared-model gap: a model used by both you and an external process can't be perfectly distinguished by identity alone.
- Not yet a published package; adapter extraction in progress (`EXTRACTION.md`).
- Client disconnect closes the upstream request: for a stream, when the next chunk write fails; before upstream response headers (all of a non-stream generation), within `DISCONNECT_POLL_S` (1 s, `laplace_serve/proxy.py`). LM Studio stops generating when that connection closes, but its log says it finishes prompt processing first (observed for streams).

## License
MIT.

LM Studio load mutations are serialized within each adapter. A fresh read-only
residency check runs before the lock and any failure guard: a single matching
instance with sufficient context admits even while another model is loading.
Cold loads require a second successful snapshot under the lock and an exact
`lms ls --json` catalog key. Failed inventory reads never mean empty inventory.
Existing instances (including `:N` identifiers and matching model keys/paths)
prevent another load. Insufficient or missing context fails admission; it is
rechecked on each request, not cached. Automatic context upgrades are not done:
this adapter cannot prove an instance is idle for external clients, and has no
atomic reservation-and-unload interface. An operator must reconcile that instance.

While the reaper unloads a model, `lms ps` can still list it. The broker queues
new requests for that model (`reason=unload-in-progress`) instead of riding on the
leaving instance, and an admitted request waits for the unload, including its
retry, to return before it loads or proxies. Each reaper unload re-checks that no
admission has pinned the victim since it was selected.

A timed-out CLI is killed and reaped. Timeouts, cancellation, nonzero exits, and
successful commands without a visible result retain the load's monotonic start
time. Until `load_timeout_s + load_grace_s` has elapsed from that start, unresolved
loads block cold loads of **any** model: pending server work is absent from the
broker's resident-memory budget. Resident admissions still use the fast path.
`load_grace_s` defaults to 90 seconds and is configurable on `LMStudioAdapter` and
as a top-level `laplaced.toml` option.

laplaced queues a request refused only by that window (`LoadGuardActive`) instead
of returning 503. It releases its admission reservation, waits until the window
ends while holding no lock (polling for client disconnect when
`cancel_admission_on_disconnect` is on), then goes through admission and the
load path again. The first admission, any guard waits, and re-admission share
the one `admit_timeout_s`: a window that would outlast what is left of it fails
at once with the 503 and `Retry-After` as before. No cold load starts inside
the window. The operator-reconciliation and fuzzy-load failures below are not
timed and still fail immediately.

Each admission takes a fresh inventory. A matching resident reconciles uncertainty;
after the deadline, no new matching or unidentified instance marks the attempt
failed and permits retry. Failed inventory reads retain the restriction. Known
other catalog models do not prevent recovery. A flaky verification read recovers
when the requested model is present, including before the deadline.

A possible fuzzy result disables retries for that requested ID until sufficient
residency is verified. The failure record then clears; unrelated catalog changes
do not permit retries. No snapshot difference proves ownership, so verification never unloads
new instances automatically, including unknown identifiers. Known other catalog
keys are excluded from fuzzy candidates. Operator cleanup may therefore be needed.

Bounded retry assumes server work becomes visible or stops within the configured
window. Killing `lms` does not establish cancellation of server-side work, and an
empty `ps` cannot prove that no server load is pending. The grace window is an
operational bound, not a server cancellation guarantee; choose it accordingly.
An unidentified new instance remains blocked for operator reconciliation even
after the deadline. This is a process-local guard; concurrent external loads of
the SAME model require coordination beyond this adapter.

Startup logs ERRORs for configured context/footprint keys absent from the catalog,
including the closest key, but continues serving.

### Model ids in requests: send the full LM Studio id

`[model_context]`, `[model_footprint_mb]`, `[model_parallel]` and `keep_loaded`
are keyed by the LM Studio model key as `lms ls` reports it. Callers must send
that full id in the request. laplaced matches an exact key first, then a bare id
that equals the segment after the last `/` of exactly one configured key (for
example `qwen3-coder-30b` for `qwen/qwen3-coder-30b`). It does not match
prefixes or aliases. An id that matches nothing logs `unconfigured model id` and
is used unchanged, with `default_context_length` (64000 by default) instead of
its configured context.

Example: with `"text-embedding-nomic-embed-text-v1.5" = 2048` in
`[model_context]`, a request for `text-embedding-nomic-embed-text-v1.5` loads the
embedder at 2048. A request for the shortened `nomic-embed-text` matches no key
and loads it at 64000.
